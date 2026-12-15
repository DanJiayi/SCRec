"""Smoke test: GPT2Model with CSAAttention swapped in, called the way
GPT2Block/GPT2Model call it (4D additive attention mask from HF), with
MLoRA crowd + global user K/V active. Verifies shapes, backward, and
numerical equivalence with the plain-MHA no-op configuration.
"""
import math
import torch
from transformers import GPT2Config, GPT2Model
from genrec.models.CSA.attention import CSAAttention

torch.manual_seed(0)

D, H, T, B, C, L0 = 64, 4, 10, 3, 32, 6
gpt2config = GPT2Config(
    vocab_size=100, n_positions=T, n_embd=D, n_layer=2, n_head=H,
    n_inner=128, resid_pdrop=0.0, embd_pdrop=0.0, attn_pdrop=0.0,
)
gpt2 = GPT2Model(gpt2config)

def build(use_mlora, use_user_kv):
    """`use_mlora` is the INTERNAL per-layer flag (adapter on this layer or
    not, derived from `mlora_last_layer_only`); MLoRA itself is always on."""
    m = GPT2Model(gpt2config)
    m.load_state_dict(gpt2.state_dict())  # identical weights
    for i, blk in enumerate(m.h):
        blk.attn = CSAAttention(
            d_model=D, layer_idx=i, num_heads=H,
            use_mlora=use_mlora, use_user_kv=use_user_kv,
            num_crowds=C, adapter_rank=8, adapter_alpha=16.0,
            n_user_tokens=L0, kv_heads=H,  # MHA: kv_heads == num_heads
            attn_pdrop=0.0,
        )
        # re-apply GPT-2 init to the new projections for a fair comparison
        m._init_weights(blk.attn)
    return m

# HF-style inputs
ids = torch.randint(1, 100, (B, T))
am = torch.ones(B, T, dtype=torch.long)
am[0, 6:] = 0; am[1, 8:] = 0            # variable padding
additive = (1.0 - am[:, None, None, :].float()) * torch.finfo(torch.float32).min
crowd = torch.randint(0, C, (B,))
u_kv = (torch.randn(B, L0, D), torch.randn(B, L0, D))
u_valid = torch.tensor([True, False, True])

m_base = build(False, False)
m_full = build(True, True)
m_full.load_state_dict(m_base.state_dict(), strict=False)
# LoRA B=0 -> delta 0 at init, so full model must equal base exactly
assert torch.allclose(
    m_base(input_ids=ids, attention_mask=additive).last_hidden_state,
    m_full(input_ids=ids, attention_mask=additive).last_hidden_state,
), "MLoRA init is not a strict no-op!"

# inject context into the full model
for blk in m_full.h:
    blk.attn.set_context(crowd=crowd, user_kv=u_kv, user_kv_valid=u_valid)

out = m_full(input_ids=ids, attention_mask=additive)
assert out.last_hidden_state.shape == (B, T, D)

loss = out.last_hidden_state.pow(2).mean()
loss.backward()
grads = [n for n, p in m_full.named_parameters() if p.grad is not None and p.grad.abs().sum() > 0]
lora_b_grads = [n for n in grads if 'lora' in n and '_B' in n]
assert lora_b_grads, "LoRA B matrices receive no gradient!"
print("backward OK, LoRA B grads flow:", lora_b_grads[:2], "...")

# incremental call through GPT2Block's own signature (kwargs incl. head_mask)
blk = m_full.h[0]
hs = torch.randn(B, 4, D)
r = blk.attn(
    hs, layer_past=None, attention_mask=None, head_mask=None,
    encoder_hidden_states=None, encoder_attention_mask=None,
    use_cache=False, output_attentions=False,
)
assert isinstance(r, tuple) and r[0].shape == (B, 4, D)
print("HF signature call OK, returns:", tuple(x.shape if hasattr(x, 'shape') else x for x in r))

# all-masked row must not produce NaN (pad user fully masked + fully padded seq)
am_bad = torch.zeros(B, T, dtype=torch.long)
add_bad = (1.0 - am_bad[:, None, None, :].float()) * torch.finfo(torch.float32).min
out_bad = m_full(input_ids=ids, attention_mask=add_bad)
assert torch.isfinite(out_bad.last_hidden_state).all(), "NaN with fully-masked rows!"
print("fully-masked row OK (finite)")

print("ALL SMOKE TESTS PASSED")
