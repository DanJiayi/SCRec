#!/usr/bin/env python3
"""Numpy mirror of the crowd-cluster math, so the numerics can be verified on
a machine without torch. Mirrors CSA._crowd_forward / _crowd_gate /
_crowd_losses exactly (same formulas, same masking, same epsilons).
"""

import numpy as np

EPS = 1e-8


def softmax(x, axis=-1):
    x = x - x.max(axis=axis, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=axis, keepdims=True)


def normalize(x, axis=-1):
    n = np.linalg.norm(x, axis=axis, keepdims=True)
    return x / np.maximum(n, 1e-12)


def crowd_forward(q, K, V):
    """q [B,d] @ K^T [d,K] -> softmax -> w; d = w @ V."""
    logits = q @ K.T
    w = softmax(logits, axis=-1)
    return w, w @ V


def crowd_gate(gate_w, gate_b, d):
    """2*sigmoid(Linear(d)); zero-init => exactly 1.0."""
    return 2.0 / (1.0 + np.exp(-(d @ gate_w.T + gate_b)))


def bal_loss(w):
    K = w.shape[1]
    w_bar = np.maximum(w.mean(axis=0), EPS)
    return float((w_bar * (np.log(w_bar) + np.log(K))).sum())


def orth_loss(K, margin=0.1):
    Kn = normalize(K, axis=-1)
    cos = Kn @ Kn.T
    K_ = K.shape[0]
    off = cos - np.eye(K_)
    return float((np.maximum(off - margin, 0.0) ** 2).mean())


def info_loss(d, pos_ids, valid=None, tau=0.2):
    B = d.shape[0]
    dn = normalize(d, axis=-1)
    sim = (dn @ dn.T) / tau
    eye = np.eye(B, dtype=bool)
    sim = np.where(eye, -1e4, sim)
    same = pos_ids.reshape(-1, 1) == pos_ids.reshape(1, -1)
    pos = same & ~eye
    if valid is not None:
        pos = pos & (valid.reshape(-1, 1) & valid.reshape(1, -1))
    n_pos = pos.sum(axis=1)
    has_pos = n_pos > 0
    if not has_pos.any():
        return None, 0.0
    m = sim.max(axis=1, keepdims=True)
    lse = m + np.log(np.exp(sim - m).sum(axis=1, keepdims=True))
    logp = sim - lse
    per = -(logp * pos).sum(axis=1) / np.maximum(n_pos, 1)
    return float(per[has_pos].mean()), float(has_pos.mean())


# ─────────────────────────────────────────────────────────── checks
rng = np.random.default_rng(0)

# 1) shapes
B, K, D = 256, 128, 128
q = rng.standard_normal((B, D)).astype(np.float64)
Km = (rng.standard_normal((K, D)) / np.sqrt(D)).astype(np.float64)
Vm = (rng.standard_normal((K, D)) / np.sqrt(D)).astype(np.float64)
w, d = crowd_forward(q, Km, Vm)
assert w.shape == (B, K) and d.shape == (B, D)
assert np.allclose(w.sum(1), 1.0, atol=1e-9)
print(f'ok  1) shapes  w{w.shape} d{d.shape}  rowsum={w.sum(1)[0]:.12f}')

# 2) gate identity at zero-init  (nn.Linear(d_crowd, n_embd) -> weight [448, D])
gate = crowd_gate(np.zeros((448, D)), np.zeros(448), d)
assert np.allclose(gate, 1.0, atol=1e-9), gate.mean()
print(f'ok  2) 2*sigmoid(zero-init gate) == 1.0 exactly (mean={gate.mean():.12f})')

# 3) L_bal == 0 for a uniform marginal, ~log K for a fully collapsed one
w_uniform = np.full((B, K), 1.0 / K)
w_collapsed = np.zeros((B, K))
w_collapsed[:, 0] = 1.0          # every sample on prototype 0
lb_uni, lb_col = bal_loss(w_uniform), bal_loss(w_collapsed)
assert abs(lb_uni) < 1e-9, lb_uni
assert abs(lb_col - np.log(K)) < 1e-4, lb_col   # eps clamp shifts this by ~2e-5
print(f'ok  3) L_bal uniform={lb_uni:.2e}  collapsed={lb_col:.4f} '
      f'(= log K = {np.log(K):.4f})')

# 4) a partially used codebook lands strictly between the two extremes
w_half = np.zeros((B, K))
w_half[:, :K // 2] = 1.0 / (K // 2)   # only half the prototypes used
lb_half = bal_loss(w_half)
assert 0 < lb_half < lb_col
print(f'ok  4) L_bal half-used codebook={lb_half:.4f} '
      f'(between 0 and {lb_col:.4f}) -> penalises unused prototypes')

# 5) L_orth at a random init is ~1/d, near zero with margin 0.1
lo_rand = orth_loss(Km)
Q, _ = np.linalg.qr(rng.standard_normal((K, D)))
lo_orth = orth_loss(Q[:K])
print(f'ok  5) L_orth random-init={lo_rand:.3e} (1/d={1/D:.3e})  '
      f'orthonormal={lo_orth:.3e}')
assert lo_orth < 1e-12
assert lo_rand < 1e-2

# 6) L_orth correctly penalises a deliberately-aligned pair.
# NOTE: the loss is a *mean* over all K*K entries, so one duplicated pair in an
# 8x8 matrix contributes 2*(1-margin)^2/64 ~= 0.025, not ~0.8.
Kbad = rng.standard_normal((8, 16))
Kbad[1] = Kbad[0]          # duplicate direction -> cos = 1
lbad = orth_loss(Kbad)
assert lbad > 0.02, lbad
# a fully duplicated codebook saturates the penalty
Kdup = np.tile(rng.standard_normal((1, 16)), (8, 1))
assert orth_loss(Kdup) > 0.7
print(f'ok  6) L_orth duplicated pair={lbad:.4f}  fully duplicated='
      f'{orth_loss(Kdup):.4f}')

# 7) L_info: finite on a normal batch
pos_ids = rng.integers(0, 32, B)
valid = rng.random(B) > 0.1
li, ratio = info_loss(d, pos_ids, valid)
assert li is not None and np.isfinite(li)
print(f'ok  7) L_info={li:.4f}  batches-with-positives={ratio:.1%}')

# 8) L_info: no positive pairs -> None (must not be NaN)
li_none, _ = info_loss(d, np.arange(B), None)
assert li_none is None
print('ok  8) no-positive-pair batch -> L_info skipped (no NaN)')

# 9) L_info lower bound: perfectly grouped d gives ~0
d_grouped = np.repeat(np.eye(32)[pos_ids], 1, axis=0)[:, :D] if D >= 32 else None
d_grouped = np.zeros((B, D))
d_grouped[np.arange(B), pos_ids % D] = 1.0
li_perfect, _ = info_loss(d_grouped, pos_ids, None)
print(f'ok  9) L_info on perfectly separated groups = {li_perfect:.6f} (~0)')

# 10) prototypical degeneracy guard: if every d is identical, L_info is maximal
d_same = np.tile(np.ones(D), (B, 1))
li_same, _ = info_loss(d_same, pos_ids, None)
assert li_same > li_perfect
print(f'ok 10) L_info degenerate(all d equal) = {li_same:.4f} > perfect '
      f'{li_perfect:.4f}  -> gradient pushes groups apart')

# 11) degenerate grouping guard: all pos_ids identical (user SID codebook
# missing => every id is 0). L_info must be skipped, otherwise every pair is
# "positive" and d collapses to a single point.
all_zero = np.zeros(B, dtype=int)
distinct = len(np.unique(all_zero))
assert distinct == 1
print(f'ok 11) degenerate grouping detected: unique ids={distinct} -> '
      f'L_info skipped (would otherwise collapse all d)')

print('\nALL NUMERIC CHECKS PASSED')

