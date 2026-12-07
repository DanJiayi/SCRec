#!/usr/bin/env python3
"""Requirement-by-requirement audit of the crowd-cluster implementation.

Greps the real source for every explicit and implied requirement from the
design thread, plus the two explicit negatives (no L2 norm on q, no
temperature on the assignment softmax). Exits non-zero on any miss.
"""
import re
import sys

SRC = 'genrec/models/CSA/model_csa.py'
src = open(SRC).read()
trainer = open('genrec/trainer.py').read()
main = open('main.py').read()
cfg = open('genrec/models/CSA/config.yaml').read()

# split so the "no temperature on assignment" negative is scoped correctly
head, _, tail = src.partition('def _crowd_losses')

failures = []


def req(name, cond):
    ok = bool(cond)
    print(('PASS  ' if ok else 'FAIL  ') + name)
    if not ok:
        failures.append(name)


# ── flag & plumbing ────────────────────────────────────────────────────
req('bash flag read with default True',
    "config.get('use_crowd_cluster', True)" in src)
req('flag exposed on the CLI (main.py)',
    "'--use_crowd_cluster'" in main)
req('flag default true in config.yaml',
    re.search(r'^use_crowd_cluster:\s*true', cfg, re.M) is not None)
req('loss weights overridable via bash',
    re.search(r'^crowd_bal_weight:', cfg, re.M) is not None and
    re.search(r'^crowd_orth_weight:', cfg, re.M) is not None and
    re.search(r'^crowd_info_weight:', cfg, re.M) is not None)

# ── buffer decoupling (pre-existing latent bug) ────────────────────────
req('user SID buffers decoupled from use_user_kv',
    re.search(r'if hasattr\(tokenizer, \'user_id2tokens\'\):\s*\n'
              r'\s*# Register as buffers', src) is not None)

# ── modules: K=128 prototypes, d_crowd=128 ─────────────────────────────
req('K = 128 prototypes (default)', "config.get('n_crowd_protos', 128)" in src)
req('d_crowd = 128 (default)', "config.get('d_crowd', 128)" in src)
req('text->crowd projection is Linear', 'nn.Linear(user_vec_dim, self.d_crowd' in src)
req('crowd_K is a learnable Parameter', 'self.crowd_K = nn.Parameter(' in src)
req('crowd_V is a learnable Parameter', 'self.crowd_V = nn.Parameter(' in src)

# ── assignment math: dot product, NO norm, NO temperature ──────────────
req('w = softmax(q @ K^T)', 'w = F.softmax(logits, dim=-1)' in src)
req('NEGATIVE: no L2 normalisation before q', 'F.normalize(vec' not in src)
req('NEGATIVE: no temperature on the assignment softmax',
    'logits /' not in head)

# ── population vector d ────────────────────────────────────────────────
req('d = w @ V', 'd = w @ self.crowd_V' in src)

# ── fusion: Linear + 2*sigmoid on the LAST layer only ──────────────────
req('gate = 2 * sigmoid(Linear(d))',
    'return 2.0 * torch.sigmoid(self.crowd_gate_proj(d))' in src)
req('gate initialised to identity (zero init)',
    'nn.init.zeros_(self.crowd_gate_proj.weight)' in src)
req('gate multiplies the last hidden state',
    'last_hidden = last_hidden * gate.unsqueeze(1)' in src)
req('NEGATIVE: gate is NOT applied per block',
    'blk.attn.set_context' in src and
    'gate' not in src[src.index('for blk in self.gpt2.h'):src.index('# Get ID-modality')])

# ── loss 1: marginal entropy balance, differentiable, EMA for monitoring ─
req('L_bal marginal is differentiable (no detach on w_bar)',
    'w_bar = w.mean(dim=0).clamp_min(1e-8)' in src)
req('L_bal targets a uniform marginal (log K)',
    'l_bal = (w_bar * (w_bar.log() + math.log(n_protos))).sum()' in src)
req('L_bal EMA tracked for monitoring only',
    "self.crowd_w_ema.mul_(self.crowd_bal_ema)" in src)

# ── loss 2: orthogonality on a read-only copy of K ─────────────────────
req('L_orth normalises a read-only copy of K',
    'K_n = F.normalize(self.crowd_K, dim=-1)' in src)
req('L_orth is a hinge with a margin',
    'l_orth = F.relu(off - self.crowd_orth_margin).pow(2).mean()' in src)
req('L_orth weight is not the dead 1e-3 scale',
    "config.get('crowd_orth_weight', 0.1)" in src)

# ── loss 3: InfoNCE on d grouped by first-digit user SID ───────────────
req('InfoNCE positives come from sid1',
    'crowd_pos_ids = self._user_id2tokens_buf[user_idx, 0]' in src)
req('InfoNCE uses cosine with a temperature',
    '(d_n @ d_n.t()) / self.crowd_info_tau' in src)
req('InfoNCE masks the self-similarity',
    'sim = sim.masked_fill(eye, -1e4)' in src)
req('InfoNCE filters rows without positives',
    'has_pos = n_pos > 0' in src)
req('InfoNCE guards the divide-by-zero', 'n_pos.clamp_min(1)' in src)
req('InfoNCE skips degenerate (single-group) batches',
    'torch.unique(pid).numel() > 1' in src)

# ── user vectors from encode_users.py ──────────────────────────────────
req('loads user_pca_embeddings_{d}d.npy',
    "user_pca_embeddings_{int(want_dim)}d.npy" in src)
req('falls back to any user_pca_embeddings_*d.npy',
    "'user_pca_embeddings_*d.npy'" in src)
req('falls back to user_embeddings.sent_emb',
    "'user_embeddings.sent_emb'" in src)
req('row count reconciled with n_users',
    'matrix.shape[0] != n_users' in src)
req('zero rows (PAD/unknown) masked out',
    'vec.abs().sum(dim=-1) > 1e-8' in src)

# ── loss wiring & safety ───────────────────────────────────────────────
req('aux losses added to the base loss',
    'outputs.loss = base_loss + crowd_loss' in src)
req('non-finite aux loss cannot poison training',
    'torch.isfinite(crowd_loss)' in src)
req('aux losses ramp in (warmup)',
    'self._crowd_step' in src and 'crowd_warmup_steps' in src)
req('_crowd_step only touched when the feature is on',
    re.search(r'if crowd_loss is not None:\s*\n(?:.*\n){0,8}?\s*self\._crowd_step \+= 1',
              src) is not None)

# ── monitoring ─────────────────────────────────────────────────────────
req('trainer logs crowd diagnostics',
    "getattr(outputs, 'crowd_stats', None)" in trainer)
req('crowd diagnostics logged to tensorboard',
    'Crowd/' in trainer)
req('prototype usage imbalance monitored',
    "stats['crowd_usage_max']" in src)
req('per-sample assignment sharpness monitored',
    "stats['crowd_entropy']" in src)

print()
if failures:
    print(f'{len(failures)} REQUIREMENT(S) MISSING:')
    for f in failures:
        print('  - ' + f)
    sys.exit(1)
print('ALL REQUIREMENTS SATISFIED')
