

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import GPT2Config, GPT2Model
import numpy as np
import os
import json
import glob
import math

from genrec.dataset import AbstractDataset
from genrec.model import AbstractModel
from genrec.tokenizer import AbstractTokenizer
from .attention import CSAAttention, _as_bool


class ResBlock(nn.Module):
    """
    A Residual Block module.

    This module performs a linear transformation followed by a SiLU activation,
    and then adds the result to the original input, creating a residual connection.

    Args:
        hidden_size (int): The size of the hidden layers in the block.
    """

    def __init__(self, hidden_size):
        super().__init__()
        self.linear = nn.Linear(hidden_size, hidden_size)
        # Initialize as an identity mapping
        torch.nn.init.zeros_(self.linear.weight)
        # Use SiLU activation to keep consistent with the Llama model
        self.act = nn.SiLU()

    def forward(self, x):
        """
        Forward pass of the ResBlock.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            torch.Tensor: Output after the residual connection and activation.
        """
        return x + self.act(self.linear(x))


class CSA(AbstractModel):
    def __init__(
        self,
        config: dict,
        dataset: AbstractDataset,
        tokenizer: AbstractTokenizer
    ):
        super(CSA, self).__init__(config, dataset, tokenizer)

        self.item_id2tokens = self._map_item_tokens().to(self.config['device'])

        # Add text embedding loading
        self.text_embeddings = self._load_text_embeddings()
        
        # Performance optimization: cache device transfers to avoid repeated conversion
        self._text_embeddings_device_cache = {}
        
        print(f"[TEXT_MODAL] Performance optimization enabled:")
        print(f"[TEXT_MODAL]   - Vectorized indexing")
        print(f"[TEXT_MODAL]   - Device caching (avoids repeated .to() calls)")
        print(f"[TEXT_MODAL]   - Expected performance improvement: 10x-100x faster")

        gpt2config = GPT2Config(
            vocab_size=tokenizer.vocab_size,
            n_positions=tokenizer.max_token_seq_len,
            n_embd=config['n_embd'],
            n_layer=config['n_layer'],
            n_head=config['n_head'],
            n_inner=config['n_inner'],
            activation_function=config['activation_function'],
            resid_pdrop=config['resid_pdrop'],
            embd_pdrop=config['embd_pdrop'],
            attn_pdrop=config['attn_pdrop'],
            layer_norm_epsilon=config['layer_norm_epsilon'],
            initializer_range=config['initializer_range'],
            eos_token_id=tokenizer.eos_token,
        )

        self.gpt2 = GPT2Model(gpt2config)
        # per-digit linear projection (for code aggregation)
        # self.W_cf = nn.ModuleList([
        #     nn.Linear(config['n_embd'], config['n_embd'], bias=False)
        #     for _ in range(self.tokenizer.n_digit)
        # ])

        self.n_pred_head = self.tokenizer.n_digit
        pred_head_list = []
        for i in range(self.n_pred_head):
            pred_head_list.append(ResBlock(self.config['n_embd']))
        self.pred_heads = nn.Sequential(*pred_head_list)

        self.temperature = self.config['temperature']
        self.loss_fct = torch.nn.CrossEntropyLoss(ignore_index=tokenizer.ignored_label)

        # ── MLoRA / User-SID KV ──────────────────────────────────────────
        self.use_mlora   = _as_bool(config.get('use_mlora',   True))
        self.use_user_kv = _as_bool(config.get('use_user_kv', True))
        # Turn off ONLY the user-SID K/V tokens while keeping the user-vector /
        # group-mean tokens (used by the `user_vec_only` ablation).
        self.use_user_sid_tokens = _as_bool(
            config.get('use_user_sid_tokens', True))
        num_crowds    = int(config.get('num_crowds',    32))
        # Default: num_kv_heads == n_head -> standard MHA, identical to the
        # original GPT-2 attention structure (no GQA).
        num_kv_heads  = int(config.get('num_kv_heads',  config['n_head']))
        assert num_kv_heads == config['n_head'], (
            "num_kv_heads != n_head enables GQA, which changes the base "
            "structure. Set num_kv_heads to n_head (4) to keep parity "
            "with the original model."
        )
        adapter_rank  = int(config.get('adapter_rank',  8))
        adapter_alpha = float(config.get('adapter_alpha', 16.0))
        n_user_tokens = int(config.get('n_user_tokens', 6))
        # The number of SID digits actually injected is decided by the tokenizer
        # (user_group_token_num, default 3). Only a subset of the stored digits
        # may be used, so keep the attention-side record in sync.
        if hasattr(tokenizer, 'user_id2tokens'):
            n_user_tokens = int(tokenizer.user_id2tokens.shape[1])
        kv_dim = num_kv_heads * (config['n_embd'] // config['n_head'])

        # mlora_last_layer_only=true (default) -> only the final transformer
        # layer gets MLoRA adapters; all earlier layers use vanilla attention.
        # mlora_last_layer_only=false -> every layer gets adapters.
        mlora_last_layer_only = _as_bool(
            config.get('mlora_last_layer_only', True), True)
        n_layers = len(self.gpt2.h)

        for layer_idx, blk in enumerate(self.gpt2.h):
            layer_use_mlora = self.use_mlora and (
                not mlora_last_layer_only or layer_idx == n_layers - 1)
            blk.attn = CSAAttention(
                d_model      = config['n_embd'],
                layer_idx    = layer_idx,
                num_heads    = config['n_head'],
                use_mlora    = layer_use_mlora,
                use_user_kv  = self.use_user_kv,
                num_crowds   = num_crowds,
                adapter_rank = adapter_rank,
                adapter_alpha= adapter_alpha,
                n_user_tokens= n_user_tokens,
                kv_heads     = num_kv_heads,
                attn_pdrop   = config.get('attn_pdrop', 0.1),
            )

        # ── User SID embedding + K/V projections ─────────────────────────
        self.user_id2tokens = None
        self.user_sid_valid = None
        # NOTE: the user SID buffers must NOT depend on `use_user_kv`, otherwise
        # disabling the K/V injection also kills the crowd-cluster pos_ids.
        if hasattr(tokenizer, 'user_id2tokens'):
            # Register as buffers so device moves happen automatically
            self.register_buffer(
                '_user_id2tokens_buf',
                tokenizer.user_id2tokens.long(),   # [n_users, n_user_tokens]
            )
            self.register_buffer(
                '_user_sid_valid_buf',
                tokenizer.user_sid_valid.bool(),   # [n_users]
            )
        else:
            self._user_id2tokens_buf = None
            self._user_sid_valid_buf = None

        # ── Learnable crowd soft-clustering (v5) ──────────────────────────
        # user vector -> q (128d) -> q @ K^T -> softmax -> w -> w @ V -> d (128d)
        # -> 2*sigmoid(Linear(d)) multiplies the last hidden layer (PEPNet/EPNet gate)
        self.use_crowd_cluster = _as_bool(config.get('use_crowd_cluster', True))
        self.n_crowd_protos     = int(config.get('n_crowd_protos', 128))
        self.d_crowd            = int(config.get('d_crowd', 128))
        self.crowd_bal_weight   = float(config.get('crowd_bal_weight', 0.01))
        self.crowd_orth_weight  = float(config.get('crowd_orth_weight', 0.1))
        self.crowd_info_weight  = float(config.get('crowd_info_weight', 0.03))
        self.crowd_bal_ema      = float(config.get('crowd_bal_ema', 0.99))
        self.crowd_orth_margin  = float(config.get('crowd_orth_margin', 0.1))
        self.crowd_info_tau     = float(config.get('crowd_info_tau', 0.2))
        self.crowd_warmup_steps = int(config.get('crowd_warmup_steps', 1000))

        # Load user vectors first: both the crowd query projection *and* the
        # SID-embedding fallback depend on whether the file exists.
        self._user_vecs = self._load_user_vectors() if self.use_crowd_cluster else None
        self._user_vecs_loaded = True
        self._user_vecs_cache = {}
        need_sid_emb = self.use_user_kv or (
            self.use_crowd_cluster and self._user_vecs is None)

        if need_sid_emb and hasattr(tokenizer, 'user_id2tokens'):
            # Total embedding slots = sum of the codebook sizes of the digits
            # that are actually used. Truncating the depth only drops the tail
            # rows: the prefix offsets are unchanged, so flat ids stay valid.
            n_used = int(self._user_id2tokens_buf.shape[1])
            total_slots = sum(tokenizer.user_sid_codebook_sizes[:n_used])
            self.user_code_emb = nn.Embedding(
                total_slots + 1, kv_dim,
                padding_idx=total_slots,
            )
            self.k_proj_u = nn.Linear(kv_dim, kv_dim, bias=False)
            self.v_proj_u = nn.Linear(kv_dim, kv_dim, bias=False)

            # ── coarse-to-fine hierarchy of the user-SID K/V tokens ────
            # The global tokens are consumed as an unordered memory: attention
            # is permutation-invariant over them, so the residual-quantisation
            # hierarchy (digit 0 = coarsest .. last digit = finest) is lost.
            #   level identity  : e_{b,l} <- E_code[c_{b,l}] + E_lvl[l]
            #   level importance: k_{b,l} <- rho^l * W_k e_{b,l}
            n_sid = int(self._user_id2tokens_buf.shape[1])
            self.use_sid_level_emb = _as_bool(
                config.get('user_sid_level_emb', True))
            self.use_sid_level_scale = _as_bool(
                config.get('user_sid_level_scale', True))
            if self.use_sid_level_emb:
                # zero-init => strictly equivalent to the previous behaviour
                self.user_level_emb = nn.Embedding(n_sid, kv_dim)
                nn.init.zeros_(self.user_level_emb.weight)
            else:
                self.user_level_emb = None
            if self.use_sid_level_scale:
                # rho = sigmoid(raw) in (0,1) => gamma_l = rho^l is a monotone
                # geometric decay; gamma_0 == 1 leaves the coarsest digit alone.
                rho0 = float(config.get('level_rho_init', 0.5))
                rho0 = min(max(rho0, 1e-4), 1.0 - 1e-4)
                self.level_rho_raw = nn.Parameter(
                    torch.tensor(math.log(rho0 / (1.0 - rho0))))
            else:
                self.level_rho_raw = None
        else:
            self.user_code_emb = None
            self.k_proj_u = None
            self.v_proj_u = None
            self.user_level_emb = None
            self.level_rho_raw = None

        if self.use_crowd_cluster:
            # The query projection input dim follows the actual user-vector
            # width (e.g. 512-d PCA), which differs from n_embd (448).
            user_vec_dim = (int(self._user_vecs.shape[1])
                            if self._user_vecs is not None else kv_dim)
            self.user_vec_dim_detected = user_vec_dim

            self.crowd_q_proj = nn.Linear(user_vec_dim, self.d_crowd, bias=False)
            # Both matrices are fully learnable; neither is normalised in place.
            # Init std = 1/sqrt(d) keeps the initial assignment moderately
            # spread out instead of near-uniform (which would learn very slowly).
            k_init = 1.0 / math.sqrt(self.d_crowd)
            self.crowd_K = nn.Parameter(
                torch.randn(self.n_crowd_protos, self.d_crowd) * k_init)
            self.crowd_V = nn.Parameter(
                torch.randn(self.n_crowd_protos, self.d_crowd) * k_init)
            # d_crowd -> n_embd projection, then 2*sigmoid so gate starts at ~1.0
            self.crowd_gate_proj = nn.Linear(self.d_crowd, config['n_embd'])
            nn.init.zeros_(self.crowd_gate_proj.weight)
            nn.init.zeros_(self.crowd_gate_proj.bias)
            # EMA of the marginal prototype usage (reduces Monte-Carlo noise)
            self.register_buffer(
                'crowd_w_ema',
                torch.full((self.n_crowd_protos,), 1.0 / self.n_crowd_protos),
            )
            self._crowd_step = 0
        else:
            self.user_vec_dim_detected = kv_dim

        # ── Extra global K/V tokens: pre-quant user vector + 2048-group mean ──────
        # Token layout (when all enabled): [SID×6 | user_vec×1 | group_vec×1]
        # Both tokens are static lookups (no gradient into the user vector table).
        # Disable independently with use_user_vec_global/use_group_vec_global.
        self.use_user_vec_global  = _as_bool(config.get('use_user_vec_global', True))
        self.use_group_vec_global = _as_bool(config.get('use_group_vec_global', True))

        # Store d1 offset so forward can recover raw d1 code from the flat token id
        # (codebook_sizes[0] == 32 == user_sid_offset[1]).
        _sid_sizes = config.get('user_sid_codebook_sizes', [32, 64, 128, 128, 256, 256])
        self._sid_offset_d1 = int(_sid_sizes[0])  # = 32 by default

        self._group_vecs        = None
        self._group_vecs_cache  = {}

        # user_vec projections: 512-d -> kv_dim, independent K and V
        # (mirrors the separate k_proj_u / v_proj_u used by the SID tokens).
        if self.use_user_vec_global and self._user_vecs is not None:
            uv_dim = int(self._user_vecs.shape[1])
            self.user_vec_k_proj = nn.Linear(uv_dim, kv_dim, bias=False)
            self.user_vec_v_proj = nn.Linear(uv_dim, kv_dim, bias=False)
        else:
            self.user_vec_k_proj = None
            self.user_vec_v_proj = None

        # group_vec projections: loaded lazily; dim determined after load
        if self.use_group_vec_global:
            self._group_vecs = self._load_group_embeddings()
            if self._group_vecs is not None:
                gv_dim = int(self._group_vecs.shape[1])
                self.group_vec_k_proj = nn.Linear(gv_dim, kv_dim, bias=False)
                self.group_vec_v_proj = nn.Linear(gv_dim, kv_dim, bias=False)
            else:
                self.group_vec_k_proj = None
                self.group_vec_v_proj = None
        else:
            self.group_vec_k_proj = None
            self.group_vec_v_proj = None

        # Add text-modality fusion layer
        text_dim = self.text_embeddings.shape[1]
        self.modality_fusion = nn.Linear(
            config['n_embd']+ text_dim,  
            config['n_embd']              
        )
        # Use text embeddings to dynamically generate per-digit code weights
        self.code_weight_fc = nn.Linear(text_dim, self.tokenizer.n_digit)
        self.text_mlp = nn.Linear(text_dim, config['n_embd'])
        # gate network: g = sigmoid(W_g [e_cf ; e_sem])
        self.gate = nn.Linear(config['n_embd'] * 2, config['n_embd'])

        self.current_epoch = 1

    def set_epoch(self, epoch: int):
        self.current_epoch = epoch

    def _load_user_vectors(self) -> torch.Tensor:
        """Load per-user vectors produced by ``preprocess/encode_users.py``.

        Preference order:
          1. ``user_pca_embeddings_{d}d.npy``  (d = ``user_vec_dim`` if given)
          2. any ``user_pca_embeddings_*d.npy`` in the processed dir
          3. ``user_embeddings.sent_emb``      (raw float32 matrix)

        Row 0 is the [PAD] user and stays all-zero, matching
        ``dataset.id_mapping['id2user']``. Users missing from the file keep a
        zero row; they are filtered out of the crowd losses via a valid mask.

        Returns:
            FloatTensor of shape [n_users, D], or None when nothing is found.
        """
        category = self.config.get('category', 'Beauty')
        cache_dir = self.config.get('cache_dir', 'cache')
        processed_dir = os.path.join(
            cache_dir, 'AmazonReviews2014', category, 'processed')

        n_users = self.dataset.n_users
        want_dim = self.config.get('user_vec_dim', None)

        matrix, src = None, None

        if want_dim:
            cand = os.path.join(processed_dir, f'user_pca_embeddings_{int(want_dim)}d.npy')
            if os.path.exists(cand):
                matrix, src = np.load(cand), cand

        if matrix is None:
            files = sorted(glob.glob(
                os.path.join(processed_dir, 'user_pca_embeddings_*d.npy')))
            if files:
                matrix, src = np.load(files[0]), files[0]

        if matrix is None:
            sent_emb = os.path.join(processed_dir, 'user_embeddings.sent_emb')
            meta_path = os.path.join(processed_dir, 'user_embeddings_meta.json')
            if os.path.exists(sent_emb) and os.path.exists(meta_path):
                with open(meta_path, 'r') as f:
                    meta = json.load(f)
                raw_dim = int(meta.get('raw_dim', 0))
                if raw_dim > 0:
                    flat = np.fromfile(sent_emb, dtype=np.float32)
                    if flat.size % raw_dim == 0:
                        matrix = flat.reshape(-1, raw_dim)
                        src = sent_emb

        if matrix is None:
            print('[CROWD] No user vector file found '
                  '(run preprocess/encode_users.py --pca-dim 512). '
                  'crowd clustering falls back to user SID embeddings.')
            return None

        if matrix.shape[0] != n_users:
            print(f'[CROWD] user vector rows ({matrix.shape[0]}) != n_users '
                  f'({n_users}); truncating/padding to match.')
            fixed = np.zeros((n_users, matrix.shape[1]), dtype=np.float32)
            m = min(n_users, matrix.shape[0])
            fixed[:m] = matrix[:m]
            matrix = fixed

        print(f'[CROWD] Loaded user vectors {matrix.shape} from {src}')
        return torch.from_numpy(matrix.astype(np.float32))

    def _load_group_embeddings(self) -> torch.Tensor:
        """Load the [2048, D] group-averaged user embeddings.

        Produced by ``preprocess/compute_group_embeddings.py``.  Returns None
        when the file is not yet present.
        """
        category  = self.config.get('category',  'Beauty')
        cache_dir = self.config.get('cache_dir', 'cache')
        processed_dir = os.path.join(
            cache_dir, 'AmazonReviews2014', category, 'processed')

        # Accept any dim; prefer the one matching the user vec dim if known.
        want_dim = getattr(self, 'user_vec_dim_detected', None)
        matrix, src = None, None

        if want_dim:
            cand = os.path.join(
                processed_dir, f'user_group_embeddings_2048x{int(want_dim)}.npy')
            if os.path.exists(cand):
                matrix, src = np.load(cand), cand

        if matrix is None:
            files = sorted(glob.glob(
                os.path.join(processed_dir, 'user_group_embeddings_2048x*.npy')))
            if files:
                matrix, src = np.load(files[-1]), files[-1]  # largest dim last

        if matrix is None:
            print('[GLOBAL_KV] Group embedding file not found '
                  '(run preprocess/compute_group_embeddings.py). '
                  'use_group_vec_global will be a no-op.')
            return None

        if matrix.shape[0] != 2048:
            print(f'[GLOBAL_KV] Group embedding has {matrix.shape[0]} rows '
                  f'(expected 2048); skipping.')
            return None

        print(f'[GLOBAL_KV] Loaded group embeddings {matrix.shape} from {src}')
        return torch.from_numpy(matrix.astype(np.float32))

    def _get_user_vectors(self, user_idx, device):
        """Lazily load user vectors and gather the requested rows.

        Returns:
            (vec [B, D] or None, valid [B] bool)
        """
        if not self._user_vecs_loaded:
            self._user_vecs = self._load_user_vectors()
            self._user_vecs_loaded = True

        if self._user_vecs is None:
            return None, None

        key = str(device)
        if key not in self._user_vecs_cache:
            self._user_vecs_cache[key] = self._user_vecs.to(device)
        table = self._user_vecs_cache[key]

        idx = user_idx.long().clamp(0, table.shape[0] - 1)
        vec = table[idx]                                   # [B, D]
        # A user is usable if the row is non-zero (encode_users leaves zeros
        # for [PAD]/unknown users).
        valid = vec.abs().sum(dim=-1) > 1e-8
        return vec, valid

    def _get_group_vector(self, user_idx, sid_tokens, device):
        """Look up the group-mean vector for each user in the batch.

        group_id = raw_d0 * 64 + raw_d1
                 = sid_tokens[:,0] * 64 + (sid_tokens[:,1] - _sid_offset_d1)

        Returns:
            (vec [B, D] or None, valid [B] bool)
        """
        if self._group_vecs is None or sid_tokens is None:
            return None, None
        # group_id needs digits 0 and 1; with user_group_token_num=1 there is
        # no second digit, so the group-vector token is simply not injected.
        if sid_tokens.shape[1] < 2:
            return None, None

        key = str(device)
        if key not in self._group_vecs_cache:
            self._group_vecs_cache[key] = self._group_vecs.to(device)
        table = self._group_vecs_cache[key]              # [2048, D]

        raw_d0 = sid_tokens[:, 0].long()                 # offset[0]=0
        raw_d1 = sid_tokens[:, 1].long() - self._sid_offset_d1  # subtract 32
        group_id = (raw_d0 * 64 + raw_d1).clamp(0, 2047)

        vec   = table[group_id]                          # [B, D]
        # A group row is valid when it is non-zero (global-mean fallback rows
        # are still non-zero as long as any user has a valid embedding).
        valid = vec.abs().sum(dim=-1) > 1e-8
        return vec, valid

    def _crowd_forward(self, user_idx, u_emb, device):
        """Soft prototype assignment -> population vector d.

        Args:
            user_idx: [B] long, remapped user ids (0 == [PAD]/unknown).
            u_emb:    [B, L, kv_dim] or None, fallback user encoding.

        Returns:
            (d [B, d_crowd] or None, w [B, n_protos] or None, valid [B] bool or None)
        """
        if not self.use_crowd_cluster:
            return None, None, None

        vec, valid = self._get_user_vectors(user_idx, device)

        if vec is None:
            # Fallback: pool the user SID embeddings (same semantic space as
            # the global K/V tokens). Used when encode_users.py was not run.
            if u_emb is None:
                return None, None, None
            vec = u_emb.mean(dim=1)                        # [B, kv_dim]
            valid = torch.ones(vec.shape[0], dtype=torch.bool, device=device)
            if self._user_sid_valid_buf is not None:
                valid = self._user_sid_valid_buf[user_idx.long()]

        q = self.crowd_q_proj(vec)                         # [B, d_crowd]
        # No normalisation, no temperature: both K and V stay fully learnable.
        logits = q @ self.crowd_K.t()                      # [B, K]
        w = F.softmax(logits, dim=-1)                      # [B, K]
        d = w @ self.crowd_V                               # [B, d_crowd]
        return d, w, valid

    def _crowd_gate(self, d):
        """2*sigmoid(Linear(d)) : starts at 1.0 so the gate is an identity."""
        return 2.0 * torch.sigmoid(self.crowd_gate_proj(d))

    def _crowd_losses(self, w, d, valid, pos_ids):
        """Entropy balance + orthogonality + supervised InfoNCE on d.

        Returns (loss, stats dict).
        """
        device = w.device
        n_protos = self.n_crowd_protos
        stats = {}
        loss = w.new_zeros(())

        # ── (a) marginal entropy balance: KL(uniform || w_bar) ────────────
        # NOTE: w_bar must stay *differentiable* w.r.t. w, otherwise this term
        # is a constant and provides no learning signal. The EMA copy is only
        # a low-variance readout for monitoring (B ~ 2*K at B=256, K=128).
        w_bar = w.mean(dim=0).clamp_min(1e-8)              # [K], differentiable
        # H(U) - H(w_bar) = sum_i w_bar_i * (log w_bar_i + log K) >= 0
        l_bal = (w_bar * (w_bar.log() + math.log(n_protos))).sum()
        with torch.no_grad():
            self.crowd_w_ema.mul_(self.crowd_bal_ema).add_(
                w.detach().mean(dim=0), alpha=1.0 - self.crowd_bal_ema)
            ema = self.crowd_w_ema.clamp_min(1e-8)
            stats['crowd_bal'] = (ema * (ema.log() + math.log(n_protos))).sum()
            stats['crowd_usage_max'] = ema.max() * n_protos
            # sharpness of the per-sample assignment (nats, max = log K)
            stats['crowd_entropy'] = -(
                w.detach() * w.detach().clamp_min(1e-8).log()).sum(-1).mean()

        # ── (b) prototype orthogonality (hinge on cosine, K == d_crowd) ───
        if self.crowd_orth_weight > 0:
            K_n = F.normalize(self.crowd_K, dim=-1)        # [K, d], read-only
            cos = K_n @ K_n.t()
            eye = torch.eye(n_protos, device=device, dtype=cos.dtype)
            off = cos - eye
            l_orth = F.relu(off - self.crowd_orth_margin).pow(2).mean()
            stats['crowd_orth'] = l_orth.detach()
            loss = loss + self.crowd_orth_weight * l_orth

        # ── (c) InfoNCE on d: pull together same first-digit user SID ────
        l_info = None
        if self.crowd_info_weight > 0 and pos_ids is not None and w.shape[0] > 1:
            # Guard against degenerate groupings: with a single distinct id
            # every pair is "positive", so the objective would collapse all d
            # onto one point. This happens when the user SID codebook is
            # missing (all ids == 0) or masked out.
            pid = pos_ids if valid is None else pos_ids[valid]
            if pid.numel() > 1 and torch.unique(pid).numel() > 1:
                d_n = F.normalize(d, dim=-1)
                sim = (d_n @ d_n.t()) / self.crowd_info_tau    # [B, B]
                eye = torch.eye(sim.shape[0], device=device, dtype=torch.bool)
                sim = sim.masked_fill(eye, -1e4)
                same = pos_ids.view(-1, 1) == pos_ids.view(1, -1)
                pos = same & ~eye
                if valid is not None:
                    vm = valid.view(-1, 1) & valid.view(1, -1)
                    pos = pos & vm
                n_pos = pos.sum(dim=1)
                has_pos = n_pos > 0
                if has_pos.any():
                    logp = sim - torch.logsumexp(sim, dim=1, keepdim=True)
                    per = -(logp * pos.float()).sum(dim=1) / n_pos.clamp_min(1)
                    l_info = per[has_pos].mean()
                    stats['crowd_info'] = l_info.detach()
                    stats['crowd_pos_ratio'] = has_pos.float().mean().detach()
                    loss = loss + self.crowd_info_weight * l_info

        loss = loss + self.crowd_bal_weight * l_bal
        return loss, stats

    def _load_text_embeddings(self) -> torch.Tensor:
        try:
            category = self.config.get('category', 'Beauty')
            # Reason for change: use cache_dir from config to support dynamic path configuration
            # Original code: hard-coded absolute path, causing permission issues
            # New code: read cache_dir from config, with a default fallback
            cache_dir = self.config.get('cache_dir', 'cache')
            processed_dir = os.path.join(cache_dir, 'AmazonReviews2014', category, 'processed')
            
            # Support dynamic dimension: read target dimension from config, use default if missing
            target_dim = self.config.get('text_embedding_dim', None)
            
            # Prefer loading the PCA embedding file with the specified dimension first
            if target_dim:
                # Reason for change: read all PCA files from dataset directory to ensure data consistency
                # Original code: read generic PCA files from root directory
                # New code: only read from dataset directory to avoid count mismatches
                dataset_pca_file = os.path.join(processed_dir, f'final_pca_embeddings_{target_dim}d.npy')
                
                # Only try files in the dataset directory
                if os.path.exists(dataset_pca_file):
                    embeddings = np.load(dataset_pca_file)
                    print(f"[TEXT_MODAL] Loaded {target_dim}D PCA text embeddings from dataset dir: {embeddings.shape}")
                    
                    # Check whether embedding count matches dataset item count
                    if embeddings.shape[0] != self.dataset.n_items:
                        print(f"[TEXT_MODAL] Dataset PCA text embeddings count ({embeddings.shape[0]}) doesn't match dataset items ({self.dataset.n_items})")
                        raise ValueError(f"[TEXT_MODAL] Dataset PCA embeddings count mismatch: {embeddings.shape[0]} vs {self.dataset.n_items}")
                    
                    return torch.from_numpy(embeddings).float()
                else:
                    print(f"[TEXT_MODAL] Specified {target_dim}D PCA file not found in dataset dir: {dataset_pca_file}")
                    print(f"[TEXT_MODAL] Falling back to default PCA file...")
            
            # Try loading the default PCA-processed text embeddings
            pca_emb_file = os.path.join(processed_dir, 'final_pca_embeddings.npy')
            if os.path.exists(pca_emb_file):
                embeddings = np.load(pca_emb_file)
                print(f"[TEXT_MODAL] Loaded default PCA text embeddings") #: {embeddings.shape}
                
                # Check whether embedding count matches dataset item count
                if embeddings.shape[0] != self.dataset.n_items:
                    print(f"[TEXT_MODAL] PCA text embeddings count ({embeddings.shape[0]}) doesn't match dataset items ({self.dataset.n_items})")
                    raise ValueError(f"[TEXT_MODAL] PCA embeddings count mismatch: {embeddings.shape[0]} vs {self.dataset.n_items}")
                
                return torch.from_numpy(embeddings).float()
            
            # If no PCA file is available, try loading raw text embeddings
            sent_emb_file = os.path.join(processed_dir, 'text-embedding-3-large.sent_emb')
            if os.path.exists(sent_emb_file):
                # Use fromfile to load the binary embedding file
                # The text-embedding-3-large model has dimension 3072
                embeddings = np.fromfile(sent_emb_file, dtype=np.float32).reshape(-1, 3072)
                print(f"[TEXT_MODAL] Loaded raw text embeddings: {embeddings.shape}")
                
                # Check whether embedding count matches dataset item count
                # Note: the dataset may include special tokens such as [PAD], while embedding files only contain real items
                expected_embeddings = self.dataset.n_items
                if embeddings.shape[0] != expected_embeddings:
                    print(f"[TEXT_MODAL] Raw text embeddings count ({embeddings.shape[0]}) doesn't match expected ({expected_embeddings})")
                    
                    # If there are more embeddings, truncate to the first N
                    if embeddings.shape[0] > expected_embeddings:
                        print(f"[TEXT_MODAL] Truncating embeddings to match expected size: {expected_embeddings}")
                        embeddings = embeddings[:expected_embeddings]
                        print(f"[TEXT_MODAL] Truncated embeddings shape: {embeddings.shape}")
                        return torch.from_numpy(embeddings).float()
                    else:
                        # If embeddings are fewer, check whether this is caused by special tokens
                        if embeddings.shape[0] == expected_embeddings - 1:
                            print(f"[TEXT_MODAL] Detected potential special token issue")
                            print(f"[TEXT_MODAL] Embeddings: {embeddings.shape[0]}, Expected: {expected_embeddings}")
                            print(f"[TEXT_MODAL] This usually means the dataset has a [PAD] token at index 0")
                            
                            # Create a placeholder embedding (all zeros) for the [PAD] token
                            pad_embedding = np.zeros((1, embeddings.shape[1]), dtype=np.float32)
                            embeddings = np.vstack([pad_embedding, embeddings])
                            print(f"[TEXT_MODAL] Added [PAD] embedding, final shape: {embeddings.shape}")
                            return torch.from_numpy(embeddings).float()
                        else:
                            raise ValueError(f"[TEXT_MODAL] Text embeddings count ({embeddings.shape[0]}) doesn't match dataset items ({expected_embeddings}) and cannot be automatically fixed")
                
                return torch.from_numpy(embeddings).float()
            
            # If none is found, raise an error directly
            raise FileNotFoundError("[TEXT_MODAL] No text embeddings found. Please ensure text embeddings are available.")
            
        except Exception as e:
            print(f"[TEXT_MODAL] Error loading text embeddings: {e}")
            raise RuntimeError(f"[TEXT_MODAL] Failed to load text embeddings: {e}")

    def _fuse_text_modality(self, id_embeddings, batch):
        batch_size = id_embeddings.shape[0]
        seq_len = id_embeddings.shape[1]
        device = id_embeddings.device
        
        # Get text embedding dimension
        text_dim = self.text_embeddings.shape[1]
        
        # Get item IDs in the batch
        item_ids = batch['input_ids']  # shape: (batch_size, seq_len)
        
        # --- Performance bottleneck optimization: replace double loops with vectorized indexing ---
        # Original code: double Python loops with very poor performance
        # text_emb = torch.zeros(batch_size, seq_len, text_dim, device=device)
        # for b in range(batch_size):
        #     for s in range(seq_len):
        #         item_id = item_ids[b, s].item()
        #         if 0 <= item_id < self.dataset.n_items:
        #             text_emb[b, s] = self.text_embeddings[item_id]
        
        # New code: vectorized indexing, complete all lookups in one step
        # Use device cache to avoid repeated device transfers
        device_key = str(device)
        if device_key not in self._text_embeddings_device_cache:
            self._text_embeddings_device_cache[device_key] = self.text_embeddings.to(device)
        
        text_embeddings_device = self._text_embeddings_device_cache[device_key]
        
        # Use item_ids directly as index; PyTorch handles all batch and sequence positions automatically
        # This line replaces the entire double loop and improves performance by orders of magnitude
        text_emb = text_embeddings_device[item_ids]  # shape: (batch_size, seq_len, text_dim)
        
        # Count valid embeddings (for debugging only; does not affect performance)
        # Note: 0 in item_ids is usually the [PAD] token and needs special handling
        valid_mask = (item_ids > 0) & (item_ids < self.dataset.n_items)
        valid_embeddings = valid_mask.sum().item()
        total_positions = batch_size * seq_len
        
        # Performance monitoring: check whether there are invalid item_ids (out of range)
        invalid_mask = (item_ids < 0) | (item_ids >= self.dataset.n_items)
        if invalid_mask.any():
            invalid_count = invalid_mask.sum().item()
            if not hasattr(self, '_invalid_id_warning_logged'):
                print(f"[TEXT_MODAL] Warning: Found {invalid_count} invalid item IDs (out of range)")
                print(f"[TEXT_MODAL] Item ID range: 0 to {self.dataset.n_items - 1}")
                self._invalid_id_warning_logged = True
        
        # Print fusion statistics (only for the first batch)
        if not hasattr(self, '_first_batch_logged'):
            # print(f"[TEXT_MODAL] Fusion stats: {valid_embeddings}/{total_positions} valid text embeddings")
            # print(f"[TEXT_MODAL] Text embedding sample: {text_emb[0, 0, :5]}")
            # print(f"[TEXT_MODAL] Text embedding norm: {torch.norm(text_emb[0, 0]):.4f}")
            print(f"[TEXT_MODAL] Using vectorized indexing for performance optimization")
            self._first_batch_logged = True
        
        # Concatenate ID and text modalities
        # fused_embeddings = torch.cat([id_embeddings, text_emb], dim=-1)
        
        # Pass through the fusion layer
        e_sem = self.text_mlp(text_emb)          # (B,S,d)
        # gate input: [e_cf ; e_sem]
        gate_inp = torch.cat([id_embeddings, e_sem], dim=-1)
        # g = sigmoid(W_g [...])
        g = torch.sigmoid(self.gate(gate_inp))  # (B,S,d)
        # e_mix = g ⊙ e_cf + (1-g) ⊙ e_sem
        fused_embeddings = g * id_embeddings + (1 - g) * e_sem
        # fused_embeddings = self.modality_fusion(fused_embeddings)
        return fused_embeddings
    
    def benchmark_fusion_performance(self, batch_size=32, seq_len=50, num_runs=100):
        import time
        
        print(f"[BENCHMARK] Starting fusion performance benchmark...")
        print(f"[BENCHMARK] Batch size: {batch_size}, Sequence length: {seq_len}, Runs: {num_runs}")
        
        # Create test data
        device = next(self.parameters()).device
        test_batch = {
            'input_ids': torch.randint(0, min(1000, self.dataset.n_items), (batch_size, seq_len), device=device)
        }
        test_id_embeddings = torch.randn(batch_size, seq_len, self.config['n_embd'], device=device)
        
        # Warm up GPU
        print(f"[BENCHMARK] Warming up GPU...")
        for _ in range(10):
            _ = self._fuse_text_modality(test_id_embeddings, test_batch)
        
        # Performance test
        print(f"[BENCHMARK] Running performance test...")
        torch.cuda.synchronize() if device.type == 'cuda' else None
        
        start_time = time.time()
        for _ in range(num_runs):
            _ = self._fuse_text_modality(test_id_embeddings, test_batch)
        
        torch.cuda.synchronize() if device.type == 'cuda' else None
        end_time = time.time()
        
        total_time = end_time - start_time
        avg_time = total_time / num_runs
        throughput = num_runs / total_time
        
        print(f"[BENCHMARK] Performance test completed!")
        print(f"[BENCHMARK] Total time: {total_time:.4f}s")
        print(f"[BENCHMARK] Average time per run: {avg_time:.6f}s")
        print(f"[BENCHMARK] Throughput: {throughput:.2f} runs/second")
        print(f"[BENCHMARK] Estimated time for 1000 batches: {avg_time * 1000:.4f}s")
        
        return {
            'total_time': total_time,
            'avg_time': avg_time,
            'throughput': throughput
        }

    def _map_item_tokens(self) -> torch.Tensor:
        """
        Maps item tokens to their corresponding item IDs.
        Supports both FAISS and RQVae codebooks.

        Returns:
            item_id2tokens (torch.Tensor): A tensor of shape (n_items, n_digit) where each row represents the semantic IDs of an item.
        """
        # Reason for change: support dynamic switching between RQVae and FAISS codebooks
        if self.config.get('use_rqvae_codebook', False):
            print(f"[RQVae] Using RQVae codebook for item token mapping")
            # Use RQVae codebook
            # Reason for change: fix index out-of-range issue; item_id should start from 0 with max n_items-1
            item_id2tokens = torch.zeros((self.dataset.n_items, self.tokenizer.n_digit), dtype=torch.long)
            
            valid_items = 0
            skipped_items = 0
            skipped_details = []  # Record detailed information for skipped items
            
            print(f"[RQVae] Start mapping {len(self.tokenizer.item2tokens)} codebook items to the dataset...")
            print(f"[RQVae] Total number of dataset items: {self.dataset.n_items}")
            print(f"[RQVae] Dataset item ID range: 0 to {self.dataset.n_items - 1}")
            
            for item in self.tokenizer.item2tokens:
                if item in self.dataset.item2id:
                    item_id = self.dataset.item2id[item]
                    # Ensure item_id is within the valid range
                    if item_id < self.dataset.n_items:
                        item_id2tokens[item_id] = torch.LongTensor(self.tokenizer.item2tokens[item])
                        valid_items += 1
                    else:
                        skip_reason = f"Item ID {item_id} exceeds dataset size {self.dataset.n_items}"
                        print(f"[WARNING] {skip_reason}")
                        skipped_details.append(f"Item '{item}' -> ID {item_id}: {skip_reason}")
                        skipped_items += 1
                else:
                    skip_reason = f"Item '{item}' not found in dataset item2id mapping"
                    print(f"[WARNING] {skip_reason}")
                    skipped_details.append(f"Item '{item}': {skip_reason}")
                    skipped_items += 1
            
            # Output detailed skip information
            if skipped_items > 0:
                print(f"\n[RQVae] Detailed skip information ({skipped_items} items):")
                for detail in skipped_details:
                    print(f"  - {detail}")
                print()
            
            print(f"[RQVae] Mapping complete: succeeded {valid_items}, skipped {skipped_items}")
            print(f"[RQVae] Final tensor shape: {item_id2tokens.shape}")
            
            return item_id2tokens
        else:
            print(f"[FAISS] Using FAISS codebook for item token mapping")
            # Use FAISS codebook (original logic)
            # Reason for change: fix index out-of-range issue; item_id should start from 0 with max n_items-1
            item_id2tokens = torch.zeros((self.dataset.n_items, self.tokenizer.n_digit), dtype=torch.long)
            
            valid_items = 0
            skipped_items = 0
            skipped_details = []  # Record detailed information for skipped items
            
            print(f"[FAISS] Start mapping {len(self.tokenizer.item2tokens)} codebook items to the dataset...")
            print(f"[FAISS] Total number of dataset items: {self.dataset.n_items}")
            print(f"[FAISS] Dataset item ID range: 0 to {self.dataset.n_items - 1}")
            
            for item in self.tokenizer.item2tokens:
                if item in self.dataset.item2id:
                    item_id = self.dataset.item2id[item]
                    # Ensure item_id is within the valid range
                    if item_id < self.dataset.n_items:
                        item_id2tokens[item_id] = torch.LongTensor(self.tokenizer.item2tokens[item])
                        valid_items += 1
                    else:
                        skip_reason = f"Item ID {item_id} exceeds dataset size {self.dataset.n_items}"
                        print(f"[WARNING] {skip_reason}")
                        skipped_details.append(f"Item '{item}' -> ID {item_id}: {skip_reason}")
                        skipped_items += 1
                else:
                    skip_reason = f"Item '{item}' not found in dataset item2id mapping"
                    print(f"[WARNING] {skip_reason}")
                    skipped_details.append(f"Item '{item}': {skip_reason}")
                    skipped_items += 1
            
            # Output detailed skip information
            if skipped_items > 0:
                print(f"\n[FAISS] Detailed skip information ({skipped_items} items):")
                for detail in skipped_details:
                    print(f"  - {detail}")
                print()
            
            print(f"[FAISS] Mapping complete: succeeded {valid_items}, skipped {skipped_items}")
            print(f"[FAISS] Final tensor shape: {item_id2tokens.shape}")
            
            return item_id2tokens

    @property
    def n_parameters(self) -> str:
        total_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        emb_params = sum(p.numel() for p in self.gpt2.get_input_embeddings().parameters() if p.requires_grad)
        return f'#Embedding parameters: {emb_params}\n' \
                f'#Non-embedding parameters: {total_params - emb_params}\n' \
                f'#Total trainable parameters: {total_params}\n'

    def forward(self, batch: dict, return_loss=True) -> torch.Tensor:
        # ── Crowd index + user K/V ────────────────────────────────────────
        crowd = None
        user_kv = None
        user_kv_valid = None
        user_idx = None
        crowd_d = None
        crowd_w = None
        crowd_valid = None
        crowd_pos_ids = None

        need_user_emb = self.use_user_kv or self.use_crowd_cluster or self.use_mlora
        # u_emb doubles as the fallback crowd representation when the
        # encode_users.py vectors are missing.
        need_u_emb = self.use_user_kv or (
            self.use_crowd_cluster and self._user_vecs is None)
        u_emb = None
        has_sid = self._user_id2tokens_buf is not None
        if need_user_emb and 'user_idx' in batch and has_sid:
            user_idx = batch['user_idx'].long()   # [B]

            # first SID digit == crowd id (offset[0] == 0, so flat id == raw code)
            crowd_pos_ids = self._user_id2tokens_buf[user_idx, 0]   # [B]

            if self.use_mlora:
                crowd = crowd_pos_ids

            u_emb_kv = None
            if need_u_emb and self.user_code_emb is not None:
                u_tokens = self._user_id2tokens_buf[user_idx]      # [B, L]
                u_emb    = self.user_code_emb(u_tokens)             # [B, L, kv_dim]
                # Coarse-to-fine augmentation, applied to the K/V injection
                # only. The crowd fallback below keeps the plain u_emb so the
                # clustering path is untouched.
                if self.user_level_emb is not None:
                    lvl = torch.arange(u_emb.shape[1], device=u_emb.device)
                    u_emb_kv = u_emb + self.user_level_emb(lvl).to(
                        u_emb.dtype).unsqueeze(0)
                else:
                    u_emb_kv = u_emb

            if self.use_user_kv:
                device = (u_emb_kv.device if u_emb_kv is not None
                          else user_idx.device)
                K_parts, V_parts, valid_parts = [], [], []

                # ── user SID tokens (one per RQ-VAE digit) ───────────────
                # Skipped when use_user_sid_tokens=false (user_vec_only
                # ablation); the crowd routing / clustering still reads the
                # SID buffer, only the K/V injection is disabled.
                if self.use_user_sid_tokens and u_emb_kv is not None:
                    K_u      = self.k_proj_u(u_emb_kv)              # [B, L, kv]
                    V_u      = self.v_proj_u(u_emb_kv)
                    if self.level_rho_raw is not None:
                        rho = torch.sigmoid(self.level_rho_raw)
                        lvl_idx = torch.arange(
                            K_u.shape[1], device=K_u.device, dtype=K_u.dtype)
                        K_u = K_u * (rho ** lvl_idx).to(K_u.dtype).view(1, -1, 1)
                    K_parts.append(K_u)
                    V_parts.append(V_u)
                    # Per-token validity: [B, n_sid] from the SID flag
                    sid_valid = self._user_sid_valid_buf[user_idx]  # [B]
                    n_sid = K_u.shape[1]
                    valid_parts.append(
                        sid_valid.unsqueeze(1).expand(-1, n_sid).bool())

                # ── extra token: pre-quantisation user vector ───────────
                if (self.use_user_vec_global
                        and self.user_vec_k_proj is not None
                        and user_idx is not None):
                    u_vec, u_vec_valid = self._get_user_vectors(
                        user_idx, device)
                    if u_vec is not None:
                        K_parts.append(
                            self.user_vec_k_proj(u_vec).unsqueeze(1))   # [B,1,kv]
                        V_parts.append(
                            self.user_vec_v_proj(u_vec).unsqueeze(1))   # [B,1,kv]
                        valid_parts.append(
                            u_vec_valid.unsqueeze(1).bool())            # [B,1]

                # ── extra token: 2048-group mean vector ────────────────
                _sid_toks = self._user_id2tokens_buf[user_idx]      # [B, L]
                if (self.use_group_vec_global
                        and self.group_vec_k_proj is not None
                        and _sid_toks is not None):
                    g_vec, g_valid = self._get_group_vector(
                        user_idx, _sid_toks, device)
                    if g_vec is not None:
                        K_parts.append(
                            self.group_vec_k_proj(g_vec).unsqueeze(1))  # [B,1,kv]
                        V_parts.append(
                            self.group_vec_v_proj(g_vec).unsqueeze(1))  # [B,1,kv]
                        valid_parts.append(
                            g_valid.unsqueeze(1).bool())                # [B,1]

                if K_parts:   # at least one global token survived
                    K_all = torch.cat(K_parts, dim=1)
                    V_all = torch.cat(V_parts, dim=1)
                    user_kv       = (K_all, V_all)
                    # [B, total_global] per-token validity for attention.py
                    user_kv_valid = torch.cat(valid_parts, dim=1)
        elif 'user_idx' in batch and (self.use_crowd_cluster or self.use_mlora):
            # No user SID codebook: crowd clustering can still run off the
            # encode_users.py vectors, and MLoRA just degrades to the shared
            # adapter (crowd stays None).
            user_idx = batch['user_idx'].long()

        for blk in self.gpt2.h:
            blk.attn.set_context(
                crowd         = crowd,
                user_kv       = user_kv,
                user_kv_valid = user_kv_valid,
            )

        # Get ID-modality embeddings
        input_tokens = self.item_id2tokens[batch['input_ids']]

        # id_embeddings = self.gpt2.wte(input_tokens).mean(dim=-2)
        # v_all = self.gpt2.wte(input_tokens)  # (B, S, L, d)
        # e_cf_list = []
        # for l in range(self.tokenizer.n_digit):
        #     e_cf_list.append(self.W_cf[l](v_all[:, :, l, :]))
        # id_embeddings = torch.stack(e_cf_list, dim=0).sum(dim=0)  # (B, S, d)

        v_all = self.gpt2.wte(input_tokens)   # (B, S, L, d)

        # Compute text embeddings for dynamic code weights
        device = v_all.device
        device_key = str(device)
        if device_key not in self._text_embeddings_device_cache:
            self._text_embeddings_device_cache[device_key] = self.text_embeddings.to(device)
        text_embeddings_device = self._text_embeddings_device_cache[device_key]
        item_ids = batch['input_ids']
        text_emb_for_weights = text_embeddings_device[item_ids]  # (B, S, text_dim)

        # Generate per-digit code weights from text embeddings
        tau0 = self.config.get("code_weight_tau", 2.0)
        epoch = getattr(self, 'current_epoch', 1)
        if epoch <= 10:
            factor = (epoch - 1) / 9.0
            tau = tau0 + (1.0 - tau0) * factor
        else:
            tau = 1.0
        code_logits = self.code_weight_fc(text_emb_for_weights)          # (B, S, L)
        weights = torch.softmax(code_logits / tau, dim=-1)               # (B, S, L)

        # Apply position-specific code weights to codebook embeddings
        id_embeddings = (v_all * weights[..., :, None]).sum(dim=-2)
        
        # Fuse ID and text modalities (gated fusion)
        fused_embeddings = self._fuse_text_modality(id_embeddings, batch)

        # Do not use other modalities
        # fused_embeddings = id_embeddings
        
        # Pass through GPT-2
        outputs = self.gpt2(
            inputs_embeds=fused_embeddings,
            attention_mask=batch['attention_mask']
        )
        last_hidden = outputs.last_hidden_state

        # ── Crowd vector d -> identity-initialised gate on the last layer ──
        crowd_loss = None
        if self.use_crowd_cluster and user_idx is not None:
            crowd_d, crowd_w, crowd_valid = self._crowd_forward(
                user_idx, u_emb, last_hidden.device)
            if crowd_d is not None:
                gate = self._crowd_gate(crowd_d)                # [B, n_embd], ~1.0 at init
                last_hidden = last_hidden * gate.unsqueeze(1)   # [B, S, n_embd]
                outputs.last_hidden_state = last_hidden         # keep the output consistent
                if return_loss:
                    crowd_loss, crowd_stats = self._crowd_losses(
                        crowd_w, crowd_d, crowd_valid, crowd_pos_ids)
                    outputs.crowd_stats = crowd_stats

        final_states = [self.pred_heads[i](last_hidden).unsqueeze(-2) for i in range(self.n_pred_head)]
        final_states = torch.cat(final_states, dim=-2)
        outputs.final_states = final_states
        if return_loss:
            assert 'labels' in batch, 'The batch must contain the labels.'
            label_mask = batch['labels'].view(-1) != -100
            selected_states = final_states.view(-1, self.n_pred_head, self.config['n_embd'])[label_mask]
            selected_states = F.normalize(selected_states, dim=-1)
            selected_states = torch.chunk(selected_states, self.n_pred_head, dim=1)
            token_emb = self.gpt2.wte.weight[1:-1]
            token_emb = F.normalize(token_emb, dim=-1)
            token_embs = torch.chunk(token_emb, self.n_pred_head, dim=0)
            token_logits = [torch.matmul(selected_states[i].squeeze(dim=1), token_embs[i].T) / self.temperature for i in range(self.n_pred_head)]
            token_labels = self.item_id2tokens[batch['labels'].view(-1)[label_mask]]
            losses = [
                self.loss_fct(token_logits[i], token_labels[:, i] - i * self.config['codebook_size'] - 1)
                for i in range(self.n_pred_head)
            ]
            base_loss = torch.mean(torch.stack(losses))
            if crowd_loss is not None:
                if self.crowd_warmup_steps > 0:
                    # ramp the auxiliary objective in so the prototypes first
                    # form a meaningful geometry from the main task alone
                    ramp = min(1.0, float(self._crowd_step)
                               / float(self.crowd_warmup_steps))
                    crowd_loss = crowd_loss * ramp
                self._crowd_step += 1
            if crowd_loss is not None and torch.isfinite(crowd_loss):
                outputs.loss = base_loss + crowd_loss
            else:
                outputs.loss = base_loss

        return outputs

    def generate(self, batch, n_return_sequences=1):
        outputs = self.forward(batch, return_loss=False)
        states = outputs.final_states.gather(
            dim=1,
            index=(batch['seq_lens'] - 1).view(-1, 1, 1, 1).expand(-1, 1, self.n_pred_head, self.config['n_embd'])
        )
        states = F.normalize(states, dim=-1)

        token_emb = self.gpt2.wte.weight[1:-1]
        token_emb = F.normalize(token_emb, dim=-1)
        token_embs = torch.chunk(token_emb, self.n_pred_head, dim=0)
        logits = [torch.matmul(states[:,0,i,:], token_embs[i].T) / self.temperature for i in range(self.n_pred_head)]
        logits = [F.log_softmax(logit, dim=-1) for logit in logits]
        token_logits = torch.cat(logits, dim=-1)    # (batch_size, n_tokens)

        item_logits = torch.gather(
            input=token_logits.unsqueeze(-2).expand(-1, self.dataset.n_items, -1),              # (batch_size, n_items, n_tokens)
            dim=-1,
            index=(self.item_id2tokens[1:,:] - 1).unsqueeze(0).expand(token_logits.shape[0], -1, -1)  # (batch_size, n_items, code_dim)
        ).mean(dim=-1)
        preds = item_logits.topk(n_return_sequences, dim=-1).indices + 1
        return preds.unsqueeze(-1)
