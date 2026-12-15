"""CSAAttention: GPT-2 attention + optional MLoRA + optional shared global
user K/V. Standard MHA (num_kv_heads == num_heads) by default, so the base
structure is identical to the original GPT-2 attention.

Design (PyTorch port of the TF reference in research/references/modules.py):

1.  MHA / GQA: Q uses `num_heads` heads; K/V use `num_kv_heads` heads.
    DEFAULT IS MHA (`kv_heads=None` -> `num_kv_heads == num_heads`), which
    matches the original GPT-2 attention dimension-for-dimension. The GQA
    path exists in code but is a strict no-op when groups == 1, and the
    model asserts num_kv_heads == n_head to prevent accidental GQA.
2.  MLoRA: shared base QKV projections + per-crowd low-rank adapters.
    `A ~ N(0, 0.01)`, `B = 0` so the adapter delta is exactly zero at
    init. The per-crowd selection is done by index_select on the
    adapter parameter stack (batch-wise gather, no python loop over crowds
    in the forward pass).
3.  Global user K/V: a small set of per-user tokens (the 6-digit user
    Semantic ID) is projected once per forward (shared across layers) and
    appended to every attention layer's K/V, visible to all Q positions
    (no causal restriction on these positions), masked out for users
    without a SID.

Degrade rules (parity with the base model):
    use_user_kv=False  -> exactly the base attention math (standard MHA,
    since num_kv_heads == num_heads is enforced by default).
"""

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


def _as_bool(value, default=True):
    """Normalise config/CLI values that may arrive as 'false'/'0'/'no' strings."""
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    return str(value).strip().lower() not in {"false", "0", "no", "off", "none"}


class CSAAttention(nn.Module):
    """Drop-in replacement for GPT2Attention with MLoRA + global user KV.

    Args:
        d_model:      model hidden dim (n_embd)
        layer_idx:    index of the block this attention lives in
        use_mlora:    build the per-crowd LoRA adapters for this layer on Q
                      and V (not K). This is an INTERNAL per-layer flag set
                      from `mlora_last_layer_only` - it is not a
                      user-facing on/off switch: MLoRA is always part of
                      the architecture, only the set of layers that carry
                      adapters is configurable.
        use_user_kv:  enable appending global user K/V
        num_crowds:   number of crowd partitions (user SID digit-0 vocab)
        adapter_rank: LoRA rank r
        adapter_alpha: LoRA scaling (effective scale = alpha / rank)
        n_user_tokens: number of user SID tokens appended as global K/V
        kv_heads:     number of K/V heads (GQA). None -> num_heads (MHA)
    """

    def __init__(
        self,
        d_model: int,
        layer_idx: int,
        num_heads: int,
        use_mlora: bool = True,
        use_user_kv: bool = False,
        num_crowds: int = 32,
        adapter_rank: int = 8,
        adapter_alpha: float = 16.0,
        n_user_tokens: int = 6,
        kv_heads: Optional[int] = None,
        attn_pdrop: float = 0.1,
    ):
        super().__init__()
        assert d_model % num_heads == 0
        self.layer_idx = layer_idx
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_head = d_model // num_heads
        self.num_kv_heads = kv_heads if kv_heads is not None else num_heads
        assert num_heads % self.num_kv_heads == 0
        self.groups = num_heads // self.num_kv_heads
        self.kv_dim = self.num_kv_heads * self.d_head

        self.use_mlora = bool(use_mlora)
        self.use_user_kv = bool(use_user_kv)
        self.num_crowds = int(num_crowds)
        self.n_user_tokens = int(n_user_tokens)
        self.adapter_scale = float(adapter_alpha) / float(adapter_rank)

        # ---- base projections (GQA dims) ----
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, self.kv_dim)
        self.v_proj = nn.Linear(d_model, self.kv_dim)
        self.out_proj = nn.Linear(d_model, d_model)

        # ---- per-crowd LoRA adapters (Q and V only) ----
        # A ~ N(0, 0.01); B = 0  =>  delta == 0 at init (strict no-op start)
        # K is intentionally excluded: LoRA paper Table 5 shows Wq+Wv > Wq+Wk+Wv
        # and dropping K halves the KV adapter parameter count.
        # `mlora_last_layer_only=true` leaves the non-final layers without
        # adapters, which is why the params are still created conditionally.
        if self.use_mlora:
            r = int(adapter_rank)
            self.lora_q_A = nn.Parameter(torch.randn(self.num_crowds, d_model, r) * 0.01)
            self.lora_q_B = nn.Parameter(torch.zeros(self.num_crowds, r, d_model))
            self.lora_v_A = nn.Parameter(torch.randn(self.num_crowds, d_model, r) * 0.01)
            self.lora_v_B = nn.Parameter(torch.zeros(self.num_crowds, r, self.kv_dim))

        self.attn_dropout = nn.Dropout(attn_pdrop)
        # runtime context (set per forward by the model, not module params)
        self._crowd = None        # LongTensor [B] or None
        self._user_kv = None      # (K, V) each [B, n_user_tokens, kv_dim] or None
        self._user_kv_valid = None  # BoolTensor [B] or None

    # ------------------------------------------------------------------
    # context injection
    # ------------------------------------------------------------------

    def set_context(self, crowd=None, user_kv=None, user_kv_valid=None):
        """Called by the model before the GPT-2 forward pass.

        crowd:         LongTensor [B], values in [0, num_crowds)
        user_kv:       tuple (K, V), each [B, n_user_tokens, kv_dim],
                       already projected and shared across all layers
        user_kv_valid: BoolTensor [B] or [B, n_user_tokens]; per-user or
                       per-token-group validity.  False entries are masked
                       out of attention for the corresponding key positions.
        """
        self._crowd = crowd
        self._user_kv = user_kv
        self._user_kv_valid = user_kv_valid

    def clear_context(self):
        self._crowd = None
        self._user_kv = None
        self._user_kv_valid = None

    # ------------------------------------------------------------------
    # LoRA delta
    # ------------------------------------------------------------------

    def _lora_delta(self, x: torch.Tensor, A: torch.Tensor, B: torch.Tensor,
                    crowd: torch.Tensor) -> torch.Tensor:
        """x: [B, T, D]; A: [C, D, r]; B: [C, r, out] -> [B, T, out]."""
        A_sel = A.index_select(0, crowd)   # [B, D, r]
        B_sel = B.index_select(0, crowd)   # [B, r, out]
        return torch.bmm(torch.bmm(x, A_sel), B_sel) * self.adapter_scale

    # ------------------------------------------------------------------
    # forward
    # ------------------------------------------------------------------

    def forward(
        self,
        hidden_states: torch.Tensor,           # [B, T, D]
        layer_past=None,
        attention_mask: Optional[torch.Tensor] = None,  # 4D additive [B,1,T,T] (HF) or 2D [B,T]
        head_mask=None,
        encoder_hidden_states=None,
        encoder_attention_mask=None,
        use_cache=False,
        output_attentions=False,
        **kwargs,
    ):
        """Signature-compatible with transformers' GPT2Attention so that
        GPT2Block can call it unchanged. head_mask / cross-attention args are
        accepted and ignored (this repo never uses them).
        """
        B, T, D = hidden_states.shape
        device = hidden_states.device

        q = self.q_proj(hidden_states)          # [B, T, D]
        k = self.k_proj(hidden_states)           # [B, T, kv_dim]
        v = self.v_proj(hidden_states)           # [B, T, kv_dim]

        # ---- MLoRA deltas (per-crowd, Q and V only) ----
        # `self.use_mlora` here only encodes "this layer carries adapters"
        # (mlora_last_layer_only); MLoRA itself is always on.
        crowd = self._crowd
        if self.use_mlora and crowd is not None:
            q = q + self._lora_delta(hidden_states, self.lora_q_A, self.lora_q_B, crowd)
            v = v + self._lora_delta(hidden_states, self.lora_v_A, self.lora_v_B, crowd)

        # ---- split heads (works for any sequence length) ----
        def split(t, n_heads):
            _, L, _ = t.shape
            return t.view(B, L, n_heads, self.d_head).transpose(1, 2)  # [B, H, L, dh]

        q = split(q, self.num_heads)             # [B, H, T, dh]
        k = split(k, self.num_kv_heads)          # [B, Hkv, T, dh]
        v = split(v, self.num_kv_heads)

        # ---- KV cache (optional; global user K/V is NOT cached) ----
        if layer_past is not None:
            k = torch.cat([layer_past[0], k], dim=2)
            v = torch.cat([layer_past[1], v], dim=2)
        present = (k, v) if use_cache is True else None
        T_local = k.shape[2]                    # local key length before globals

        # ---- optional global user K/V ----
        has_global = self.use_user_kv and self._user_kv is not None
        if has_global:
            K_u, V_u = self._user_kv            # [B, l0, kv_dim] each
            l0 = K_u.shape[1]
            K_u = split(K_u, self.num_kv_heads)  # [B, Hkv, l0, dh]
            V_u = split(V_u, self.num_kv_heads)
            k = torch.cat([k, K_u], dim=2)      # [B, Hkv, T_local+l0, dh]
            v = torch.cat([v, V_u], dim=2)
            S = T_local + l0
        else:
            S = T_local

        # ---- GQA broadcast: [B, Hkv, S, dh] -> [B, H, S, dh] (no-op for MHA) ----
        if self.groups > 1:
            k = k.repeat_interleave(self.groups, dim=1)
            v = v.repeat_interleave(self.groups, dim=1)

        # ---- scores ----
        q = q * (1.0 / math.sqrt(self.d_head))
        scores = torch.matmul(q, k.transpose(-2, -1))  # [B, H, T, S]

        # ---- mask construction ----
        # causal over the T_local local keys (tril handles incremental decoding
        # too: query i may attend to cached keys 0..T_local - T + i);
        # global user positions are visible to ALL query rows.
        causal = torch.tril(
            torch.ones(T, T_local, dtype=torch.bool, device=device)
        )                                             # [T, T_local]
        if has_global:
            glob_visible = torch.ones(T, S - T_local, dtype=torch.bool, device=device)
            score_mask = torch.cat([causal, glob_visible], dim=-1).view(1, 1, T, S)
        else:
            score_mask = causal.view(1, 1, T, S)

        # key padding: HF passes a 4D additive mask [B,1,T,T_local]; a raw 2D
        # [B, T_local] mask is also accepted for manual calls.
        if attention_mask is not None:
            if attention_mask.dim() == 4:
                additive = attention_mask
                if has_global and additive.shape[-1] == T_local:
                    pad = torch.zeros(
                        *additive.shape[:-1], S - T_local,
                        device=device, dtype=additive.dtype
                    )                                # [B,1,T, l0]; zeros keep globals unmasked
                    additive = torch.cat([additive, pad], dim=-1)
                scores = scores + additive
            else:
                local = attention_mask.to(torch.bool).view(B, 1, 1, T_local)
                if has_global:
                    valid = self._user_kv_valid
                    n_glob = S - T_local
                    if valid is None:
                        glob = torch.ones(B, 1, 1, n_glob, dtype=torch.bool, device=device)
                    elif valid.dim() == 2:
                        # per-token-group validity: [B, n_glob] -> [B,1,1,n_glob]
                        glob = valid.to(torch.bool).view(B, 1, 1, n_glob)
                    else:
                        # per-user validity: [B] broadcast to every global token
                        glob = valid.view(B, 1, 1, 1).expand(B, 1, 1, n_glob)
                    key_ok = torch.cat([local, glob], dim=-1)  # [B,1,1,S]
                else:
                    key_ok = local
                score_mask = score_mask & key_ok

        scores = scores.masked_fill(~score_mask, torch.finfo(scores.dtype).min)
        attn = F.softmax(scores, dim=-1)
        attn = self.attn_dropout(attn)

        out = torch.matmul(attn, v)              # [B, H, T, dh]
        out = out.transpose(1, 2).reshape(B, T, D)
        out = self.out_proj(out)

        # GPT2Attention convention: (attn_output, present[, attentions])
        outputs = (out, present)
        if output_attentions:
            outputs = outputs + (attn,)
        return outputs
