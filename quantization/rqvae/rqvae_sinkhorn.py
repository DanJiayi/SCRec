"""Sinkhorn RQ-VAE: soft uniform assignment + hard capacity fix.

Assignment pipeline per layer:
  1. Convert distances to log-domain similarities.
  2. Run ``n_iters`` Sinkhorn iterations (row ↔ column normalisation) so that
     each column sum converges to N/K  (strict uniform target).
  3. Argmax-harden the soft matrix to obtain hard codes.
  4. Apply a lightweight greedy capacity-fix pass (identical to the one in
     ``balanced_argmin``) for the rare cases where argmax still leaves a code
     overloaded.  This restores the hard ``<= ceil(capacity_ratio * N / K)``
     guarantee without touching samples already correctly assigned.

New classes (all existing files are untouched):
  - sinkhorn_assign          : full pipeline described above
  - SinkhornVQEmbedding      : VQEmbedding subclass using sinkhorn_assign
  - SinkhornRQBottleneck     : heterogeneous-codebook bottleneck
  - SinkhornRQVAE            : top-level model (mirrors BalancedRQVAE)
  - generate_codebook_sinkhorn : whole-dataset encoding with global Sinkhorn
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
from .rqvae import VQEmbedding, RQBottleneck
from .rqvae_balanced import BalancedVQEmbedding, balanced_argmin


# ---------------------------------------------------------------------------
# Core: Sinkhorn soft assignment → argmax → capacity fix
# ---------------------------------------------------------------------------

def sinkhorn_assign(
    distances: torch.Tensor,
    n_iters: int = 5,
    tau: float = 0.1,
    capacity_ratio: float = 1.2,
) -> torch.Tensor:
    """Sinkhorn-based capacity-constrained hard assignment.

    Args:
        distances: ``[N, K]`` distance matrix (smaller = closer).
        n_iters:   number of Sinkhorn normalisation rounds (default 5).
        tau:       temperature; smaller → closer to nearest-neighbour,
                   larger → more uniform.  (default 0.1)
        capacity_ratio: hard upper-bound applied in the fix-up pass;
                   each code gets at most ``ceil(capacity_ratio * N / K)``
                   samples.  Must be >= 1.0.

    Returns:
        ``[N]`` int64 tensor of assigned code indices.
    """
    N, K = distances.shape

    # ── Step 1: log-domain similarity ──────────────────────────────────────
    # log_q[i, k]  ∝  -distances[i, k] / tau
    log_q = -distances / max(tau, 1e-8)                            # [N, K]
    # Numerical stabilisation: subtract row max before iterating
    log_q = log_q - log_q.max(dim=1, keepdim=True).values

    # ── Step 2: Sinkhorn iterations ────────────────────────────────────────
    # Target column-sum = N/K (uniform allocation)
    log_col_target = math.log(N / K + 1e-8)
    for _ in range(n_iters):
        # Row normalisation: each row sums to 1
        log_q = log_q - torch.logsumexp(log_q, dim=1, keepdim=True)
        # Column normalisation: each column sum → N/K
        log_q = log_q - (
            torch.logsumexp(log_q, dim=0, keepdim=True) - log_col_target
        )

    # ── Step 3: Argmax hard assignment ────────────────────────────────────
    codes = log_q.argmax(dim=-1)                                   # [N]

    # ── Step 4: Capacity fix-up (greedy eviction, same as balanced_argmin) ─
    # Sinkhorn argmax almost always satisfies the cap, but we enforce it hard.
    cap = math.ceil(capacity_ratio * N / K)
    for _ in range(K):
        counts = torch.bincount(codes, minlength=K)
        overloaded_mask = counts > cap
        if not overloaded_mask.any():
            break

        overloaded_idxs = overloaded_mask.nonzero(as_tuple=False).squeeze(1)
        for oc in overloaded_idxs.tolist():
            sample_idxs = (codes == oc).nonzero(as_tuple=False).squeeze(1)
            d_oc = distances[sample_idxs, oc]
            _, sorted_order = d_oc.sort()
            evict = sorted_order[cap:]
            if evict.numel() == 0:
                continue
            evict_global = sample_idxs[evict]
            counts_now = torch.bincount(codes, minlength=K)
            full_mask = counts_now >= cap
            d_evict = distances[evict_global].clone()
            d_evict[:, full_mask] = float("inf")
            codes[evict_global] = d_evict.argmin(dim=-1)

    return codes


# ---------------------------------------------------------------------------
# SinkhornVQEmbedding
# ---------------------------------------------------------------------------

class SinkhornVQEmbedding(VQEmbedding):
    """VQEmbedding that uses sinkhorn_assign for find_nearest_embedding.

    EMA update and restart_unused_codes are inherited unchanged.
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
        n_iters: int = 5,
        tau: float = 0.1,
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
        self.n_iters = n_iters
        self.tau = tau

    @torch.no_grad()
    def find_nearest_embedding(self, inputs: torch.Tensor) -> torch.Tensor:
        distances = self.compute_distances(inputs)       # [..., n_embed+1]
        distances_no_pad = distances[..., : self.n_embed]

        orig_shape = distances_no_pad.shape[:-1]
        N = distances_no_pad.reshape(-1, self.n_embed).shape[0]
        flat_dist = distances_no_pad.reshape(N, self.n_embed)

        flat_codes = sinkhorn_assign(
            flat_dist,
            n_iters=self.n_iters,
            tau=self.tau,
            capacity_ratio=self.capacity_ratio,
        )
        return flat_codes.reshape(orig_shape)


# ---------------------------------------------------------------------------
# SinkhornRQBottleneck
# ---------------------------------------------------------------------------

class SinkhornRQBottleneck(nn.Module):
    """RQBottleneck with SinkhornVQEmbedding; supports heterogeneous code_shape."""

    def __init__(
        self,
        latent_shape: int,
        code_shape: List[int],
        decay: float = 0.99,
        shared_codebook: bool = False,
        restart_unused_codes: bool = True,
        commitment_loss: str = "cumsum",
        capacity_ratio: float = 1.2,
        n_iters: int = 5,
        tau: float = 0.1,
    ):
        super().__init__()
        self.latent_shape = latent_shape
        self.code_shape = code_shape
        self.shared_codebook = shared_codebook
        self.restart_unused_codes = restart_unused_codes
        self.n_embed = list(code_shape)
        self.decay = [decay] * len(code_shape)
        self.commitment_loss = commitment_loss

        def _make_cb(n_embed, decay):
            return SinkhornVQEmbedding(
                n_embed=n_embed,
                embed_dim=latent_shape,
                decay=decay,
                restart_unused_codes=restart_unused_codes,
                capacity_ratio=capacity_ratio,
                n_iters=n_iters,
                tau=tau,
            )

        if shared_codebook:
            cb0 = _make_cb(self.n_embed[0], self.decay[0])
            self.codebooks = nn.ModuleList([cb0] * len(code_shape))
        else:
            self.codebooks = nn.ModuleList([
                _make_cb(self.n_embed[i], self.decay[i])
                for i in range(len(code_shape))
            ])

    # ── residual quantization (identical to RQBottleneck) ──────────────────
    def quantize(self, x: torch.Tensor):
        residual = x.detach().clone()
        quant_list = []
        code_list = []
        aggregated = torch.zeros_like(x)
        for i in range(len(self.code_shape)):
            quant, code = self.codebooks[i](residual)
            residual.sub_(quant)
            aggregated.add_(quant)
            quant_list.append(aggregated.clone())
            code_list.append(code.unsqueeze(-1))
        codes = torch.cat(code_list, dim=-1)
        return quant_list, codes

    def forward(self, x: torch.Tensor):
        quant_list, codes = self.quantize(x)
        commitment_loss = self._commitment_loss(x, quant_list)
        quants_trunc = quant_list[-1]
        quants_trunc = x + (quants_trunc - x).detach()
        return quants_trunc, commitment_loss, codes

    def _commitment_loss(self, x, quant_list):
        losses = [(x - q.detach()).pow(2.0).mean() for q in quant_list]
        return torch.mean(torch.stack(losses))

    @torch.no_grad()
    def embed_code(self, code: torch.Tensor) -> torch.Tensor:
        code_slices = torch.chunk(code, chunks=code.shape[-1], dim=-1)
        embeds = [self.codebooks[i].embed(s) for i, s in enumerate(code_slices)]
        return torch.cat(embeds, dim=-2).sum(-2)


# ---------------------------------------------------------------------------
# SinkhornRQVAE
# ---------------------------------------------------------------------------

class SinkhornRQVAE(nn.Module):
    """RQ-VAE with Sinkhorn-based assignment.

    Mirrors ``BalancedRQVAE`` exactly; only the codebook module differs.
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
        n_iters: int = 5,
        tau: float = 0.1,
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
            assert len(code_shape) == num_levels

        self.quantizer = SinkhornRQBottleneck(
            latent_shape=latent_size,
            code_shape=code_shape,
            decay=decay,
            shared_codebook=False,
            restart_unused_codes=True,
            capacity_ratio=capacity_ratio,
            n_iters=n_iters,
            tau=tau,
        )
        self.code_shape = code_shape
        self.loss_type = loss_type
        self.latent_loss_weight = latent_loss_weight
        self.num_levels = num_levels
        self.capacity_ratio = capacity_ratio
        self.n_iters = n_iters
        self.tau = tau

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
# Global Sinkhorn codebook generation
# ---------------------------------------------------------------------------

def generate_codebook_sinkhorn(
    model: SinkhornRQVAE,
    embeddings: torch.Tensor,          # [N, D] float32
    entity_ids: list,
    device: torch.device,
    codebook_path: str,
    batch_size: int = 4096,
    capacity_ratio: float = 1.2,
    n_iters: int = 5,
    tau: float = 0.1,
) -> str:
    """Encode all entities with global Sinkhorn balanced assignment.

    Mirrors ``generate_codebook_balanced`` but uses ``sinkhorn_assign``
    on the full [N, K_l] distance matrix for each layer.
    """
    logging.info("[SINKHORN-CODEBOOK] Starting global Sinkhorn encoding ...")
    model.to(device)
    model.eval()

    N = embeddings.shape[0]
    num_levels = model.num_levels
    code_shape = model.code_shape

    # ── Encode all inputs through MLP encoder ──────────────────────────────
    z_list = []
    loader = DataLoader(TensorDataset(embeddings), batch_size=batch_size, shuffle=False)
    with torch.no_grad():
        for (batch,) in tqdm(loader, desc="  Encoding z_e"):
            z_list.append(model.encode(batch.to(device)).cpu())
    z_all = torch.cat(z_list, dim=0)   # [N, latent_dim]

    # ── Residual quantisation layer by layer with global Sinkhorn ──────────
    residual = z_all.clone()
    all_codes = torch.zeros(N, num_levels, dtype=torch.long)

    for layer_idx in range(num_levels):
        K_l = code_shape[layer_idx]
        cap = math.ceil(capacity_ratio * N / K_l)
        cb: SinkhornVQEmbedding = model.quantizer.codebooks[layer_idx]

        dist_chunks = []
        chunk_size = 8192
        with torch.no_grad():
            for start in range(0, N, chunk_size):
                end = min(start + chunk_size, N)
                r_chunk = residual[start:end].to(device)
                d_chunk = cb.compute_distances(r_chunk)[..., :K_l].cpu()
                dist_chunks.append(d_chunk)
        dist_all = torch.cat(dist_chunks, dim=0)   # [N, K_l]

        codes_l = sinkhorn_assign(dist_all, n_iters=n_iters, tau=tau,
                                  capacity_ratio=capacity_ratio)
        all_codes[:, layer_idx] = codes_l

        with torch.no_grad():
            cb_weight = cb.weight[:-1, :].cpu()
            q_l = cb_weight[codes_l]
        residual = residual - q_l

        final_counts = torch.bincount(codes_l, minlength=K_l)
        logging.info(
            f"  Layer {layer_idx+1}/{num_levels}  K={K_l}  cap={cap}  "
            f"max_assigned={int(final_counts.max())}  "
            f"n_iters={n_iters}  tau={tau}"
        )

    # ── Write JSON ──────────────────────────────────────────────────────────
    codes_np = all_codes.numpy()
    id2codes = {entity_ids[i]: codes_np[i].tolist() for i in range(N)}
    os.makedirs(os.path.dirname(os.path.abspath(codebook_path)), exist_ok=True)
    with open(codebook_path, "w", encoding="utf-8") as f:
        json.dump(id2codes, f)

    logging.info(f"[SINKHORN-CODEBOOK] Saved to {codebook_path}")
    return codebook_path
