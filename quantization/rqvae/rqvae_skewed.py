"""Skewed (anti-balanced) RQ-VAE with per-code quota-constrained assignment.

Opposite of ``rqvae_balanced.py``: instead of capping every code at
``ceil(capacity_ratio * N / K)`` (uniform allocation), a small number of
"dominant" codes are given a huge quota and the remaining codes share a tiny
residual quota, forcing most samples into a few clusters.

Quota definition for a layer with ``K`` codes, ``top_k`` dominant codes and
``skew_share`` in [0, 1]:
    - the first ``top_k`` codes (ids 0..top_k-1) split ``skew_share * N``
      equally;
    - the remaining ``K - top_k`` codes split ``(1 - skew_share) * N`` equally;
    - integer rounding is distributed so that the caps sum exactly to ``N``.

For layer 0 with ``K = 32, top_k = 15, skew_share = 0.9`` this means 15 codes
each take ~6% of users (90% total) while the other 17 codes each take ~0.6%.

New classes (original files are untouched):
  - build_quota_caps        : per-code capacity vector summing to N
  - skewed_argmin           : vectorized greedy quota-constrained assignment
  - SkewedVQEmbedding       : VQEmbedding subclass that uses skewed_argmin
  - SkewedRQBottleneck      : RQBottleneck subclass with SkewedVQEmbedding
  - SkewedRQVAE             : top-level model; supports heterogeneous codebooks
  - generate_codebook_skewed: whole-dataset encoding with global quotas
"""
from __future__ import annotations

import json
import logging
import math
import os
from typing import List, Union

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from .layers import MLP
from .rqvae import VQEmbedding


# ---------------------------------------------------------------------------
# Core: quota caps + vectorized greedy assignment
# ---------------------------------------------------------------------------

def build_quota_caps(
    n: int,
    k: int,
    top_k: int = 15,
    skew_share: float = 0.9,
) -> torch.Tensor:
    """Return per-code capacity caps (int64 ``[k]``) summing to ``n``.

    The first ``top_k`` codes share ``skew_share * n`` equally; the remaining
    ``k - top_k`` codes share the rest.  When ``top_k`` is 0 or >= k the caps
    degrade to a uniform split (no skew can be expressed).
    """
    k = int(k)
    if k <= 0:
        return torch.zeros(0, dtype=torch.long)

    top_k = int(max(0, min(int(top_k), k)))
    if top_k == 0 or top_k >= k:
        base, rem = divmod(int(n), k)
        return torch.tensor(
            [base + (1 if i < rem else 0) for i in range(k)],
            dtype=torch.long,
        )

    share = float(min(max(float(skew_share), 0.0), 1.0))
    n_top = int(round(share * n))
    n_rest = int(n) - n_top

    caps = [0] * k
    base, rem = divmod(n_top, top_k)
    for i in range(top_k):
        caps[i] = base + (1 if i < rem else 0)

    rest = k - top_k
    base, rem = divmod(n_rest, rest)
    for j in range(rest):
        caps[top_k + j] = base + (1 if j < rem else 0)

    return torch.tensor(caps, dtype=torch.long)


def skewed_argmin(
    distances: torch.Tensor,
    top_k: int = 15,
    skew_share: float = 0.9,
) -> torch.Tensor:
    """Quota-constrained hard assignment (opposite of ``balanced_argmin``).

    Args:
        distances: ``[N, K]`` distance matrix (smaller = closer).
        top_k: number of dominant codes (ids 0..top_k-1) that absorb
            ``skew_share`` of the samples.
        skew_share: fraction of samples assigned to the dominant codes,
            in [0, 1].

    Returns:
        ``[N]`` int64 tensor of assigned code indices.

    Algorithm (same greedy skeleton as ``balanced_argmin``, per-code caps):
        1. Start from plain argmin.
        2. Iteratively detect codes whose count exceeds ``caps[k]``, keep the
           nearest ``caps[k]`` samples, and re-assign the rest to the nearest
           code that still has remaining capacity.
    """
    N, K = distances.shape
    caps = build_quota_caps(N, K, top_k, skew_share).to(distances.device)

    codes = distances.argmin(dim=-1)  # [N]

    max_iters = max(1, 3 * K)
    for _ in range(max_iters):
        counts = torch.bincount(codes, minlength=K)
        overloaded_mask = counts > caps
        if not bool(overloaded_mask.any()):
            break

        overloaded_idxs = overloaded_mask.nonzero(as_tuple=False).squeeze(1)
        changed = False
        for oc in overloaded_idxs.tolist():
            sample_idxs = (codes == oc).nonzero(as_tuple=False).squeeze(1)
            cap_oc = int(caps[oc].item())
            if sample_idxs.numel() <= cap_oc:
                continue

            d_oc = distances[sample_idxs, oc]
            _, sorted_order = d_oc.sort()
            evict = sorted_order[cap_oc:]
            if evict.numel() == 0:
                continue

            evict_global = sample_idxs[evict]

            counts_now = torch.bincount(codes, minlength=K)
            free_mask = counts_now < caps
            if not bool(free_mask.any()):
                continue

            d_evict = distances[evict_global].clone()
            d_evict[:, ~free_mask] = float("inf")
            new_codes = d_evict.argmin(dim=-1)
            codes[evict_global] = new_codes
            changed = True

        if not changed:
            break

    return codes


# ---------------------------------------------------------------------------
# SkewedVQEmbedding
# ---------------------------------------------------------------------------

class SkewedVQEmbedding(VQEmbedding):
    """VQEmbedding that uses quota-constrained ``skewed_argmin`` assignment."""

    def __init__(
        self,
        n_embed: int,
        embed_dim: int,
        ema: bool = True,
        decay: float = 0.99,
        restart_unused_codes: bool = True,
        eps: float = 1e-5,
        skew_top_k: int = 15,
        skew_share: float = 0.9,
    ):
        super().__init__(
            n_embed=n_embed,
            embed_dim=embed_dim,
            ema=ema,
            decay=decay,
            restart_unused_codes=restart_unused_codes,
            eps=eps,
        )
        self.skew_top_k = int(skew_top_k)
        self.skew_share = float(skew_share)

    @torch.no_grad()
    def find_nearest_embedding(self, inputs: torch.Tensor) -> torch.Tensor:
        distances = self.compute_distances(inputs)       # [..., n_embed+1]
        distances_no_pad = distances[..., : self.n_embed]

        orig_shape = distances_no_pad.shape[:-1]
        N = distances_no_pad.reshape(-1, self.n_embed).shape[0]
        flat_dist = distances_no_pad.reshape(N, self.n_embed)

        flat_codes = skewed_argmin(
            flat_dist, top_k=self.skew_top_k, skew_share=self.skew_share)
        return flat_codes.reshape(orig_shape)


# ---------------------------------------------------------------------------
# SkewedRQBottleneck
# ---------------------------------------------------------------------------

class SkewedRQBottleneck(nn.Module):
    """RQBottleneck with SkewedVQEmbedding codebooks (heterogeneous code_shape)."""

    def __init__(
        self,
        latent_shape: int,
        code_shape: List[int],
        decay: float = 0.99,
        shared_codebook: bool = False,
        restart_unused_codes: bool = True,
        commitment_loss: str = "cumsum",
        skew_top_k: Union[int, List[int]] = 15,
        skew_share: float = 0.9,
    ):
        super().__init__()

        self.latent_shape = latent_shape
        self.code_shape = list(code_shape)
        self.shared_codebook = shared_codebook
        self.restart_unused_codes = restart_unused_codes
        self.n_embed = list(code_shape)
        self.decay = [decay] * len(self.code_shape)
        self.commitment_loss = commitment_loss
        self.skew_share = float(skew_share)

        if isinstance(skew_top_k, (list, tuple)):
            assert len(skew_top_k) == len(self.code_shape), (
                f"len(skew_top_k)={len(skew_top_k)} != "
                f"len(code_shape)={len(self.code_shape)}")
            self.skew_top_k = [int(x) for x in skew_top_k]
        else:
            base_k = self.code_shape[0] if self.code_shape else 1
            self.skew_top_k = [
                max(1, min(int(k), int(round(int(skew_top_k) * k / base_k))))
                for k in self.code_shape
            ]

        if shared_codebook:
            cb0 = SkewedVQEmbedding(
                self.n_embed[0],
                latent_shape,
                decay=self.decay[0],
                restart_unused_codes=restart_unused_codes,
                skew_top_k=self.skew_top_k[0],
                skew_share=self.skew_share,
            )
            self.codebooks = nn.ModuleList([cb0] * len(self.code_shape))
        else:
            self.codebooks = nn.ModuleList([
                SkewedVQEmbedding(
                    self.n_embed[idx],
                    latent_shape,
                    decay=self.decay[idx],
                    restart_unused_codes=restart_unused_codes,
                    skew_top_k=self.skew_top_k[idx],
                    skew_share=self.skew_share,
                )
                for idx in range(len(self.code_shape))
            ])

    # ── residual quantization (identical to RQBottleneck) ──────────────────
    def quantize(self, x: torch.Tensor):
        residual_feature = x.detach().clone()
        quant_list = []
        code_list = []
        aggregated_quants = torch.zeros_like(x)
        for i in range(len(self.code_shape)):
            quant, code = self.codebooks[i](residual_feature)
            residual_feature.sub_(quant)
            aggregated_quants.add_(quant)
            quant_list.append(aggregated_quants.clone())
            code_list.append(code.unsqueeze(-1))
        codes = torch.cat(code_list, dim=-1)
        return quant_list, codes

    def forward(self, x: torch.Tensor):
        quant_list, codes = self.quantize(x)
        commitment_loss = self.compute_commitment_loss(x, quant_list)
        quants_trunc = quant_list[-1]
        quants_trunc = x + (quants_trunc - x).detach()
        return quants_trunc, commitment_loss, codes

    def compute_commitment_loss(self, x: torch.Tensor, quant_list):
        loss_list = []
        for quant in quant_list:
            partial_loss = (x - quant.detach()).pow(2.0).mean()
            loss_list.append(partial_loss)
        return torch.mean(torch.stack(loss_list))

    @torch.no_grad()
    def embed_code(self, code: torch.Tensor) -> torch.Tensor:
        code_slices = torch.chunk(code, chunks=code.shape[-1], dim=-1)
        embeds = [self.codebooks[i].embed(s) for i, s in enumerate(code_slices)]
        return torch.cat(embeds, dim=-2).sum(-2)


# ---------------------------------------------------------------------------
# SkewedRQVAE
# ---------------------------------------------------------------------------

class SkewedRQVAE(nn.Module):
    """RQ-VAE with quota-constrained (anti-balanced) codebook assignment."""

    def __init__(
        self,
        input_size: int,
        hidden_sizes: List[int],
        latent_size: int,
        num_levels: int,
        code_book_sizes: Union[int, List[int]],
        dropout: float,
        decay: float = 0.99,
        loss_type: str = "mse",
        latent_loss_weight: float = 0.25,
        skew_top_k: Union[int, List[int]] = 15,
        skew_share: float = 0.9,
        **kwargs,
    ):
        super().__init__()
        assert loss_type in ("mse", "l1")

        self.encoder = MLP(input_size, list(hidden_sizes), latent_size, dropout=dropout)
        hidden_sizes_rev = list(hidden_sizes)[::-1]
        self.decoder = MLP(latent_size, hidden_sizes_rev, input_size, dropout=dropout)

        if isinstance(code_book_sizes, int):
            code_shape = [code_book_sizes] * num_levels
        else:
            code_shape = list(code_book_sizes)
            assert len(code_shape) == num_levels, (
                f"len(code_book_sizes)={len(code_shape)} != num_levels={num_levels}"
            )

        self.quantizer = SkewedRQBottleneck(
            latent_shape=latent_size,
            code_shape=code_shape,
            decay=decay,
            shared_codebook=False,
            restart_unused_codes=True,
            skew_top_k=skew_top_k,
            skew_share=skew_share,
        )
        self.code_shape = code_shape
        self.loss_type = loss_type
        self.latent_loss_weight = latent_loss_weight
        self.num_levels = num_levels
        self.skew_top_k = self.quantizer.skew_top_k   # resolved per-layer list
        self.skew_share = float(skew_share)

    def forward(self, xs: torch.Tensor):
        z_e = self.encoder(xs)
        z_q, quant_loss, code = self.quantizer(z_e)
        out = self.decoder(z_q)
        return out, quant_loss, code

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def decode(self, z_q: torch.Tensor) -> torch.Tensor:
        return self.decoder(z_q)

    @torch.no_grad()
    def get_codes(self, xs: torch.Tensor) -> torch.Tensor:
        z_e = self.encode(xs)
        _, _, code = self.quantizer(z_e)
        return code

    def compute_loss(self, out, quant_loss, code, xs=None, valid=False):
        if self.loss_type == "mse":
            loss_recon = F.mse_loss(out, xs, reduction="mean")
        else:
            loss_recon = F.l1_loss(out, xs, reduction="mean")

        loss_latent = quant_loss
        if valid:
            loss_recon = loss_recon * xs.shape[0] * xs.shape[1]
            loss_latent = loss_latent * xs.shape[0]

        loss_total = loss_recon + self.latent_loss_weight * loss_latent
        return {
            "loss_total": loss_total,
            "loss_recon": loss_recon,
            "loss_latent": loss_latent,
            "codes": [code],
        }


# ---------------------------------------------------------------------------
# Global skewed codebook generation
# ---------------------------------------------------------------------------

def generate_codebook_skewed(
    model: SkewedRQVAE,
    embeddings: torch.Tensor,          # [N, D] float32
    entity_ids: list,
    device: torch.device,
    codebook_path: str,
    batch_size: int = 4096,
    skew_top_k=None,
    skew_share: float = None,
) -> str:
    """Encode all entities with **global** quota-constrained assignment.

    Mirrors ``generate_codebook_balanced``: residuals are computed layer by
    layer across the whole dataset, and ``skewed_argmin`` is run on the full
    ``[N, K_l]`` distance matrix each layer (global quotas).

    Args:
        skew_top_k: optional override for the dominant-code count.  ``None``
            uses ``model.skew_top_k`` (per-layer list); int / list also accepted.
        skew_share: optional override for the dominant share, default
            ``model.skew_share``.
    """
    logging.info("[SKEWED-CODEBOOK] Starting global skewed encoding ...")
    model.to(device)
    model.eval()

    N = embeddings.shape[0]
    num_levels = model.num_levels
    code_shape = model.code_shape

    if skew_top_k is None:
        raw_top_k = model.skew_top_k
    elif isinstance(skew_top_k, (list, tuple)):
        raw_top_k = [int(x) for x in skew_top_k]
    else:
        base_k = code_shape[0]
        raw_top_k = [max(1, min(int(k), int(round(int(skew_top_k) * k / base_k))))
                     for k in code_shape]
    if skew_share is None:
        skew_share = model.skew_share
    skew_share = float(skew_share)

    # --- Step 1: encode all inputs through the MLP encoder ---
    z_list: List[torch.Tensor] = []
    loader = DataLoader(TensorDataset(embeddings), batch_size=batch_size, shuffle=False)
    with torch.no_grad():
        for (batch,) in tqdm(loader, desc="  Encoding z_e"):
            z_list.append(model.encode(batch.to(device)).cpu())
    z_all = torch.cat(z_list, dim=0)   # [N, latent_dim]

    # --- Step 2: residual quantization layer by layer with global quotas ---
    residual = z_all.clone()
    all_codes = torch.zeros(N, num_levels, dtype=torch.long)

    for layer_idx in range(num_levels):
        K_l = code_shape[layer_idx]
        top_k_l = int(raw_top_k[layer_idx])
        caps = build_quota_caps(N, K_l, top_k_l, skew_share)
        cb: SkewedVQEmbedding = model.quantizer.codebooks[layer_idx]

        dist_chunks = []
        chunk_size = 8192
        with torch.no_grad():
            for start in range(0, N, chunk_size):
                end = min(start + chunk_size, N)
                r_chunk = residual[start:end].to(device)
                d_chunk = cb.compute_distances(r_chunk)[..., :K_l].cpu()
                dist_chunks.append(d_chunk)
        dist_all = torch.cat(dist_chunks, dim=0)   # [N, K_l]

        codes_l = skewed_argmin(dist_all, top_k=top_k_l, skew_share=skew_share)
        all_codes[:, layer_idx] = codes_l

        with torch.no_grad():
            cb_weight = cb.weight[:-1, :].cpu()   # [K_l, embed_dim]
            q_l = cb_weight[codes_l]               # [N, embed_dim]
        residual = residual - q_l

        final_counts = torch.bincount(codes_l, minlength=K_l)
        logging.info(
            f"  Layer {layer_idx+1}/{num_levels}  K={K_l}  top_k={top_k_l}  "
            f"share={skew_share:.2f}  cap_max={int(caps.max())}  "
            f"cap_min={int(caps.min())}  "
            f"max_assigned={int(final_counts.max())}  "
            f"empty={int((final_counts == 0).sum())}"
        )

    # --- Step 3: write JSON {entity_id: [c0, c1, ..., cL-1]} ---
    codes_np = all_codes.numpy()
    id2codes = {
        entity_ids[i]: codes_np[i].tolist()
        for i in range(N)
    }
    os.makedirs(os.path.dirname(os.path.abspath(codebook_path)), exist_ok=True)
    with open(codebook_path, "w", encoding="utf-8") as f:
        json.dump(id2codes, f)

    logging.info(f"[SKEWED-CODEBOOK] Saved to {codebook_path}")
    return codebook_path
