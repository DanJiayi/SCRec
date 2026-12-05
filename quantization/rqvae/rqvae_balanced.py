"""Balanced RQ-VAE with per-layer capacity-constrained assignment.

Each codebook entry is assigned at most ceil(capacity_ratio * N / K) samples,
guaranteeing near-uniform utilization (the 1.2x relaxed upper bound).

New classes (original rqvae.py is untouched):
  - balanced_argmin        : vectorized greedy capacity-constrained assignment
  - BalancedVQEmbedding    : VQEmbedding subclass that uses balanced_argmin
  - BalancedRQBottleneck   : RQBottleneck subclass with BalancedVQEmbedding
  - BalancedRQVAE          : RQVAE subclass; supports heterogeneous code_book_sizes
  - generate_codebook_balanced : whole-dataset encoding with global balance
"""
from __future__ import annotations

import json
import logging
import math
import os
from typing import List, Union

import numpy as np
import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

from .layers import MLP
from .rqvae import VQEmbedding, RQBottleneck, RQVAE


# ---------------------------------------------------------------------------
# Core: vectorized greedy balanced assignment
# ---------------------------------------------------------------------------

def balanced_argmin(distances: torch.Tensor, capacity_ratio: float = 1.2) -> torch.Tensor:
    """Capacity-constrained hard assignment.

    Args:
        distances: ``[N, K]`` distance matrix (smaller = closer).
        capacity_ratio: each code gets at most ``ceil(capacity_ratio * N / K)``
            samples.  Must be >= 1.0.

    Returns:
        ``[N]`` int64 tensor of assigned code indices.

    Algorithm (vectorized greedy):
        1. Start from plain argmin (minimum-distortion assignment).
        2. Iteratively detect overloaded codes, keep the nearest *cap* samples
           in each overloaded code, and re-assign the rest to the best
           non-full code.
        Runs at most K rounds; in practice 1-3 rounds suffice.
    """
    N, K = distances.shape
    cap = math.ceil(capacity_ratio * N / K)

    # Initial assignment: each sample picks its nearest code
    codes = distances.argmin(dim=-1)  # [N]

    for _ in range(K):
        counts = torch.bincount(codes, minlength=K)   # [K]
        overloaded_mask = counts > cap                 # [K] bool
        if not overloaded_mask.any():
            break

        overloaded_idxs = overloaded_mask.nonzero(as_tuple=False).squeeze(1)  # [n_over]
        for oc in overloaded_idxs.tolist():
            # Indices of samples currently assigned to this overloaded code
            sample_mask = codes == oc                             # [N] bool
            sample_idxs = sample_mask.nonzero(as_tuple=False).squeeze(1)  # [m]

            # Keep the *cap* samples with smallest distance; evict the rest
            d_oc = distances[sample_idxs, oc]                    # [m]
            _, sorted_order = d_oc.sort()
            keep = sorted_order[:cap]
            evict = sorted_order[cap:]

            if evict.numel() == 0:
                continue

            evict_global = sample_idxs[evict]                    # global indices

            # For evicted samples: pick best code that is NOT yet full
            counts_now = torch.bincount(codes, minlength=K)
            full_mask = counts_now >= cap                         # [K]
            d_evict = distances[evict_global]                     # [n_evict, K]
            d_evict[:, full_mask] = float("inf")                  # block full codes
            new_codes = d_evict.argmin(dim=-1)                   # [n_evict]
            codes[evict_global] = new_codes

    return codes


# ---------------------------------------------------------------------------
# BalancedVQEmbedding
# ---------------------------------------------------------------------------

class BalancedVQEmbedding(VQEmbedding):
    """VQEmbedding that uses balanced_argmin during find_nearest_embedding.

    ``capacity_ratio`` controls the per-code upper-bound:
        max_count <= ceil(capacity_ratio * N / K)

    The EMA update and restart_unused_codes logic are inherited unchanged.
    """

    def __init__(
        self,
        n_embed: int,
        embed_dim: int,
        ema: bool = True,
        decay: float = 0.99,
        restart_unused_codes: bool = True,
        eps: float = 1e-5,
        capacity_ratio: float = 1.2,
    ):
        super().__init__(
            n_embed=n_embed,
            embed_dim=embed_dim,
            ema=ema,
            decay=decay,
            restart_unused_codes=restart_unused_codes,
            eps=eps,
        )
        self.capacity_ratio = capacity_ratio

    @torch.no_grad()
    def find_nearest_embedding(self, inputs: torch.Tensor) -> torch.Tensor:
        """Return balanced hard codes for *inputs*.

        When called on a large batch (e.g. the whole dataset), this enforces
        the global capacity constraint.  During training on mini-batches the
        constraint is per-batch, which still steers EMA towards uniform usage.
        """
        # distances shape: [..., n_embed]  (parent adds +1 for padding; we slice it off)
        distances = self.compute_distances(inputs)   # [..., n_embed+1]
        # Drop the padding column (last)
        distances_no_pad = distances[..., : self.n_embed]  # [..., n_embed]

        orig_shape = distances_no_pad.shape[:-1]           # e.g. (B,) or (B, h, w)
        N = distances_no_pad.reshape(-1, self.n_embed).shape[0]
        flat_dist = distances_no_pad.reshape(N, self.n_embed)

        flat_codes = balanced_argmin(flat_dist, self.capacity_ratio)  # [N]
        return flat_codes.reshape(orig_shape)


# ---------------------------------------------------------------------------
# BalancedRQBottleneck
# ---------------------------------------------------------------------------

class BalancedRQBottleneck(RQBottleneck):
    """RQBottleneck with BalancedVQEmbedding codebooks.

    Supports heterogeneous ``code_shape`` (different K per layer).
    """

    def __init__(
        self,
        latent_shape: int,
        code_shape: List[int],
        decay: float = 0.99,
        shared_codebook: bool = False,
        restart_unused_codes: bool = True,
        commitment_loss: str = "cumsum",
        capacity_ratio: float = 1.2,
    ):
        # Call nn.Module.__init__ directly to avoid RQBottleneck creating
        # vanilla VQEmbedding objects that we would then replace anyway.
        nn.Module.__init__(self)

        self.latent_shape = latent_shape
        self.code_shape = code_shape
        self.shared_codebook = shared_codebook
        self.restart_unused_codes = restart_unused_codes
        self.n_embed = list(code_shape)
        self.decay = [decay] * len(code_shape)
        self.commitment_loss = commitment_loss
        self.capacity_ratio = capacity_ratio

        if shared_codebook:
            cb0 = BalancedVQEmbedding(
                self.n_embed[0],
                latent_shape,
                decay=self.decay[0],
                restart_unused_codes=restart_unused_codes,
                capacity_ratio=capacity_ratio,
            )
            self.codebooks = nn.ModuleList([cb0] * len(code_shape))
        else:
            self.codebooks = nn.ModuleList([
                BalancedVQEmbedding(
                    self.n_embed[idx],
                    latent_shape,
                    decay=self.decay[idx],
                    restart_unused_codes=restart_unused_codes,
                    capacity_ratio=capacity_ratio,
                )
                for idx in range(len(code_shape))
            ])


# ---------------------------------------------------------------------------
# BalancedRQVAE
# ---------------------------------------------------------------------------

class BalancedRQVAE(nn.Module):
    """RQ-VAE with balanced codebook assignment.

    Differences from ``RQVAE``:
      - ``code_book_sizes`` accepts either a single int (applied to all layers)
        or a list of ints (one per layer) for heterogeneous codebooks.
      - Internally uses ``BalancedRQBottleneck``.
    """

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
        capacity_ratio: float = 1.2,
        **kwargs,
    ):
        super().__init__()
        assert loss_type in ("mse", "l1")

        self.encoder = MLP(input_size, list(hidden_sizes), latent_size, dropout=dropout)
        hidden_sizes_rev = list(hidden_sizes)[::-1]
        self.decoder = MLP(latent_size, hidden_sizes_rev, input_size, dropout=dropout)

        # Normalise code_book_sizes to a list
        if isinstance(code_book_sizes, int):
            code_shape = [code_book_sizes] * num_levels
        else:
            code_shape = list(code_book_sizes)
            assert len(code_shape) == num_levels, (
                f"len(code_book_sizes)={len(code_shape)} != num_levels={num_levels}"
            )

        self.quantizer = BalancedRQBottleneck(
            latent_shape=latent_size,
            code_shape=code_shape,
            decay=decay,
            shared_codebook=False,
            restart_unused_codes=True,
            capacity_ratio=capacity_ratio,
        )
        self.code_shape = code_shape
        self.loss_type = loss_type
        self.latent_loss_weight = latent_loss_weight
        self.num_levels = num_levels
        self.capacity_ratio = capacity_ratio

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
# Global-balanced codebook generation
# ---------------------------------------------------------------------------

def generate_codebook_balanced(
    model: BalancedRQVAE,
    embeddings: torch.Tensor,          # [N, D] float32
    entity_ids: list,
    device: torch.device,
    codebook_path: str,
    batch_size: int = 4096,
    capacity_ratio: float = 1.2,
) -> str:
    """Encode all entities with **global** balanced assignment.

    Unlike mini-batch encoding (which only enforces per-batch balance),
    this function:
      1. Encodes residuals layer by layer across the whole dataset.
      2. Runs ``balanced_argmin`` on the full [N, K_l] distance matrix for
         each layer, so the capacity constraint holds globally.

    Returns the path to the written JSON file.
    """
    logging.info("[BALANCED-CODEBOOK] Starting global balanced encoding ...")
    model.to(device)
    model.eval()

    N = embeddings.shape[0]
    num_levels = model.num_levels
    code_shape = model.code_shape

    # --- Step 1: encode all inputs through the MLP encoder ---
    z_list: List[torch.Tensor] = []
    dataset = TensorDataset(embeddings)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    with torch.no_grad():
        for (batch,) in tqdm(loader, desc="  Encoding z_e"):
            z_list.append(model.encode(batch.to(device)).cpu())
    z_all = torch.cat(z_list, dim=0)   # [N, latent_dim]

    # --- Step 2: residual quantization layer by layer, globally balanced ---
    residual = z_all.clone()
    all_codes = torch.zeros(N, num_levels, dtype=torch.long)

    for layer_idx in range(num_levels):
        K_l = code_shape[layer_idx]
        cap = math.ceil(capacity_ratio * N / K_l)
        cb: BalancedVQEmbedding = model.quantizer.codebooks[layer_idx]

        # Compute distances for all N samples at once
        # We chunk to avoid OOM on very large N
        dist_chunks = []
        chunk_size = 8192
        with torch.no_grad():
            for start in range(0, N, chunk_size):
                end = min(start + chunk_size, N)
                r_chunk = residual[start:end].to(device)
                d_chunk = cb.compute_distances(r_chunk)[..., :K_l].cpu()
                dist_chunks.append(d_chunk)
        dist_all = torch.cat(dist_chunks, dim=0)   # [N, K_l]

        # Global balanced assignment
        codes_l = balanced_argmin(dist_all, capacity_ratio)   # [N]
        all_codes[:, layer_idx] = codes_l

        # Compute quantized vectors and subtract for next residual
        with torch.no_grad():
            # Gather embeddings from codebook weight (exclude padding row)
            cb_weight = cb.weight[:-1, :].cpu()   # [K_l, embed_dim]
            q_l = cb_weight[codes_l]               # [N, embed_dim]
        residual = residual - q_l

        logging.info(
            f"  Layer {layer_idx+1}/{num_levels}  K={K_l}  cap={cap}  "
            f"max_assigned={int(torch.bincount(codes_l, minlength=K_l).max())}"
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

    logging.info(f"[BALANCED-CODEBOOK] Saved to {codebook_path}")
    return codebook_path
