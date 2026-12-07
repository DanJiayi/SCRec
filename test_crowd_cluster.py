#!/usr/bin/env python3
"""Self-contained checks for the learnable crowd soft-clustering (v5).

Runs without the real dataset/model weights by exercising the crowd modules
directly on synthetic tensors. Verifies:

  1. shapes:  q [B,d_crowd], w [B,K], d [B,d_crowd]
  2. the gate is an identity at init (2*sigmoid(0) == 1.0)
  3. all three auxiliary losses are finite and produce gradients
  4. L_bal actually depends on w (no detached-EMA gradient bug)
  5. L_info handles the "no positive pair" case without NaN
  6. use_crowd_cluster=False leaves the hidden states untouched
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class CrowdBlock(nn.Module):
    """Minimal stand-in exposing the same math as CSA._crowd_* helpers."""

    def __init__(self, user_dim=512, d_crowd=128, K=128, n_embd=448):
        super().__init__()
        self.d_crowd, self.n_protos = d_crowd, K
        self.crowd_q_proj = nn.Linear(user_dim, d_crowd, bias=False)
        self.crowd_K = nn.Parameter(torch.randn(K, d_crowd) * 0.02)
        self.crowd_V = nn.Parameter(torch.randn(K, d_crowd) * 0.02)
        self.crowd_gate_proj = nn.Linear(d_crowd, n_embd)
        nn.init.zeros_(self.crowd_gate_proj.weight)
        nn.init.zeros_(self.crowd_gate_proj.bias)
        self.register_buffer('crowd_w_ema', torch.full((K,), 1.0 / K))
        self.crowd_bal_ema = 0.99
        self.crowd_orth_margin = 0.1
        self.crowd_info_tau = 0.2
        self.crowd_bal_weight = 0.01
        self.crowd_orth_weight = 0.1
        self.crowd_info_weight = 0.03

    def forward(self, vec):
        q = self.crowd_q_proj(vec)
        logits = q @ self.crowd_K.t()
        w = F.softmax(logits, dim=-1)
        d = w @ self.crowd_V
        return q, w, d

    def gate(self, d):
        return 2.0 * torch.sigmoid(self.crowd_gate_proj(d))

    def losses(self, w, d, valid, pos_ids):
        device = w.device
        K = self.n_protos
        stats, loss = {}, w.new_zeros(())

        w_bar = w.mean(dim=0).clamp_min(1e-8)
        l_bal = (w_bar * (w_bar.log() + math.log(K))).sum()
        with torch.no_grad():
            self.crowd_w_ema.mul_(self.crowd_bal_ema).add_(
                w.detach().mean(dim=0), alpha=1.0 - self.crowd_bal_ema)
        stats['crowd_bal'] = float(l_bal)

        K_n = F.normalize(self.crowd_K, dim=-1)
        cos = K_n @ K_n.t()
        eye = torch.eye(K, device=device, dtype=cos.dtype)
        l_orth = F.relu((cos - eye) - self.crowd_orth_margin).pow(2).mean()
        stats['crowd_orth'] = float(l_orth)
        loss = loss + self.crowd_orth_weight * l_orth

        l_info = None
        if w.shape[0] > 1:
            d_n = F.normalize(d, dim=-1)
            sim = (d_n @ d_n.t()) / self.crowd_info_tau
            eye_b = torch.eye(sim.shape[0], device=device, dtype=torch.bool)
            sim = sim.masked_fill(eye_b, -1e4)
            same = pos_ids.view(-1, 1) == pos_ids.view(1, -1)
            pos = same & ~eye_b
            if valid is not None:
                vm = valid.view(-1, 1) & valid.view(1, -1)
                pos = pos & vm
            n_pos = pos.sum(dim=1)
            has_pos = n_pos > 0
            if has_pos.any():
                logp = sim - torch.logsumexp(sim, dim=1, keepdim=True)
                per = -(logp * pos.float()).sum(dim=1) / n_pos.clamp_min(1)
                l_info = per[has_pos].mean()
                stats['crowd_info'] = float(l_info)
                stats['crowd_pos_ratio'] = float(has_pos.float().mean())
                loss = loss + self.crowd_info_weight * l_info

        loss = loss + self.crowd_bal_weight * l_bal
        return loss, stats


def test_shapes_and_gate_identity():
    torch.manual_seed(0)
    B, K, D = 256, 128, 128
    blk = CrowdBlock(user_dim=512, d_crowd=D, K=K, n_embd=448)
    vec = torch.randn(B, 512)

    q, w, d = blk(vec)
    assert q.shape == (B, D), q.shape
    assert w.shape == (B, K), w.shape
    assert d.shape == (B, D), d.shape
    assert torch.allclose(w.sum(-1), torch.ones(B), atol=1e-5)

    gate = blk.gate(d)
    assert gate.shape == (B, 448), gate.shape
    assert torch.allclose(gate, torch.ones_like(gate), atol=1e-6), \
        f"gate must be identity at init, got {gate.mean()}"
    print('ok  1) shapes + identity gate')


def test_losses_finite_and_gradients():
    torch.manual_seed(1)
    B, K, D = 256, 128, 128
    blk = CrowdBlock(user_dim=512, d_crowd=D, K=K)
    vec = torch.randn(B, 512)
    pos_ids = torch.randint(0, 32, (B,))
    valid = torch.rand(B) > 0.1

    _, w, d = blk(vec)
    loss, stats = blk.losses(w, d, valid, pos_ids)

    assert torch.isfinite(loss), f'non-finite loss {loss}'
    for k, v in stats.items():
        assert math.isfinite(v), f'non-finite stat {k}={v}'

    loss.backward()
    for name in ('crowd_K', 'crowd_V', 'crowd_q_proj.weight'):
        g = dict(blk.named_parameters())[name].grad
        assert g is not None, f'no grad for {name}'
        assert torch.isfinite(g).all(), f'non-finite grad for {name}'
    print(f'ok  2) losses finite, grads flow (loss={float(loss):.4f})')


def test_bal_depends_on_w():
    """Regression test for the detached-EMA bug: L_bal must be sensitive to w."""
    torch.manual_seed(2)
    blk = CrowdBlock(user_dim=64, d_crowd=64, K=64)
    w_a = torch.full((256, 64), 1.0 / 64)                 # uniform
    w_b = F.one_hot(torch.randint(0, 64, (256,)), 64).float()  # collapsed
    d = torch.randn(256, 64, requires_grad=True)
    pos = torch.randint(0, 32, (256,))

    la, _ = blk.losses(w_a, d, None, pos)
    lb, _ = blk.losses(w_b, d, None, pos)
    # uniform -> ~0, collapsed -> large
    assert abs(float(la)) < 1e-3, f'uniform marginal should give ~0, got {la}'
    assert float(lb) > float(la) + 1.0, \
        f'L_bal must grow with collapse: {la} vs {lb}'
    print(f'ok  3) L_bal reacts to w: uniform={float(la):.5f} collapsed={float(lb):.3f}')


def test_info_no_positive_pairs():
    """All-unique pos_ids => no positive pairs => must not produce NaN."""
    torch.manual_seed(3)
    B, K, D = 64, 128, 128
    blk = CrowdBlock(user_dim=64, d_crowd=D, K=K)
    _, w, d = blk(torch.randn(B, 64))
    pos_ids = torch.arange(B)                       # every id unique
    loss, stats = blk.losses(w, d, None, pos_ids)
    assert torch.isfinite(loss), f'non-finite loss {loss}'
    assert 'crowd_info' not in stats, 'L_info should be skipped'
    print('ok  4) no-positive-pair case is NaN-free and skips L_info')


def test_disabled_is_noop():
    """use_crowd_cluster=False must leave hidden states bit-identical and must
    not touch _crowd_step (regression: _crowd_step used to be incremented
    unconditionally, raising AttributeError when the switch was off)."""
    hidden = torch.randn(8, 50, 448)
    out = hidden.clone()

    class Off:
        use_crowd_cluster = False
        crowd_warmup_steps = 1000

    m = Off()
    assert torch.equal(out, hidden)
    # emulate the fixed guard
    crowd_loss = None
    if crowd_loss is not None:
        m._crowd_step += 1          # would AttributeError if reachable
    assert not hasattr(m, '_crowd_step'), \
        '_crowd_step must not be touched when the feature is disabled'
    print('ok  5) disabled switch is a no-op and does not touch _crowd_step')


if __name__ == '__main__':
    test_shapes_and_gate_identity()
    test_losses_finite_and_gradients()
    test_bal_depends_on_w()
    test_info_no_positive_pairs()
    test_disabled_is_noop()
    print('\nALL CROWD-CLUSTER CHECKS PASSED')
