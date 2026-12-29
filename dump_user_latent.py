#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Dump the RQ-VAE encoder latent z_e that the quantizer used for SID assignment.

Supported model types (``--model-type``):
    sinkhorn  SinkhornRQVAE (default, legacy behaviour)
    balanced  BalancedRQVAE  (train_rqvae_user_sid_balanced.py)
    naive     capacity-unconstrained RQ-VAE ablation.  Built as a
              BalancedRQVAE with a huge ``capacity_ratio`` (from
              quantization/rqvae_user_naive_config.yaml), or as a plain RQVAE
              if the given config only has a scalar ``code_book_size``.
    skewed    SkewedRQVAE (anti-balanced quota-constrained assignment,
              train_rqvae_user_sid_skewed.py).

The encoder output z_e (shape [N, latent_dim]) is the exact vector that the
quantizer sees at layer 0.  Additionally dumps every per-layer residual

    r_d = z_e - sum(q_0 .. q_{d-1})

which is the exact input seen when assigning layer d (d = 1..L-1).
Residuals share the same row order as z_e / user_ids.

Outputs (written to --out-dir)
------------------------------
    user_latent_z{d}d.npy                       float32 [N, latent_dim]  (z_e)
    user_residual_before_layer{1..L-1}_{d}d.npy float32 [N, latent_dim]
    user_latent_z{d}d_user_ids.json             list[str] aligned with rows

Default --out-dir:
    sinkhorn : <base>            (legacy, keeps existing layout)
    balanced : <base>/latent_balanced
    naive    : <base>/latent_naive
    skewed   : <base>/latent_skewed
so that the ablations never overwrite each other's
``user_latent_z256d.npy``.

Row alignment
-----------
Rows are produced by ``train_rqvae_user_sid.load_user_matrix`` with
``drop_pad_row=True`` (same as training), so row i == user_ids[i] ==
a key in the corresponding user codebook JSON.

Examples
--------
    # Sinkhorn (legacy default)
    python3 dump_user_latent.py --category Beauty

    # Balanced ablation
    python3 dump_user_latent.py --category Beauty --model-type balanced

    # Naive (no capacity constraint) ablation
    python3 dump_user_latent.py --category Beauty --model-type naive

    # Skewed (anti-balanced) ablation
    python3 dump_user_latent.py --category Beauty --model-type skewed
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from quantization.rqvae.rqvae import RQVAE  # noqa: E402
from quantization.rqvae.rqvae_balanced import BalancedRQVAE  # noqa: E402
from quantization.rqvae.rqvae_sinkhorn import SinkhornRQVAE  # noqa: E402
from quantization.rqvae.rqvae_skewed import SkewedRQVAE  # noqa: E402
from train_rqvae_user_sid import load_user_matrix, resolve_input  # noqa: E402


# ------------------------------------------------------------------ constants

MODEL_TYPES = ("sinkhorn", "balanced", "naive", "skewed")

DEFAULT_CONFIGS = {
    "sinkhorn": "quantization/rqvae_user_sinkhorn_config.yaml",
    "balanced": "quantization/rqvae_user_balanced_config.yaml",
    "naive": "quantization/rqvae_user_naive_config.yaml",
    "skewed": "quantization/rqvae_user_skewed_config.yaml",
}

CKPT_SUFFIX = {
    "sinkhorn": "user-sinkhorn",
    "balanced": "user-balanced",
    "naive": "user-naive",
    "skewed": "user-skewed",
}


# ------------------------------------------------------------------ helpers

def _default_out_dir(category: str, model_type: str) -> Path:
    """Prefer the data disk when available, fall back to cache/."""
    autodl = Path("/root/autodl-tmp/SCRec_latent")
    base = autodl if autodl.parent.exists() else (
        Path("cache") / "AmazonReviews2014" / category / "processed")
    if model_type == "sinkhorn":
        return base
    return base / f"latent_{model_type}"


def _default_ckpt(category: str, model_type: str) -> Path:
    suffix = CKPT_SUFFIX[model_type]
    autodl = Path(f"/root/autodl-tmp/SCRec_runs/ckpt/{category}/rqvae")
    local = Path("ckpt") / category / "rqvae"
    for base in (autodl, local):
        cand = base / f"rqvae-{category}-{suffix}.pth"
        if cand.exists():
            return cand
    # caller will report missing
    return local / f"rqvae-{category}-{suffix}.pth"


def build_model(model_type: str, cfg: dict, input_size: int, latent_dim: int):
    """Construct the architecture matching the given model type / config."""
    hidden = list(cfg["hidden_dim"])
    beta = float(cfg["beta"])

    if model_type == "sinkhorn":
        code_book_sizes = cfg["code_book_sizes"]
        if isinstance(code_book_sizes, int):
            code_shape = [code_book_sizes] * int(cfg["num_layers"])
        else:
            code_shape = list(code_book_sizes)
        return SinkhornRQVAE(
            input_size=input_size,
            hidden_sizes=hidden,
            latent_size=latent_dim,
            num_levels=int(cfg["num_layers"]),
            code_book_sizes=code_shape,
            dropout=float(cfg["dropout"]),
            decay=0.99,
            loss_type="mse",
            latent_loss_weight=beta,
            capacity_ratio=float(cfg.get("capacity_ratio", 1.2)),
            n_iters=int(cfg.get("sinkhorn_iters", 5)),
            tau=float(cfg.get("sinkhorn_tau", 0.1)),
        )

    if model_type == "skewed":
        return SkewedRQVAE(
            input_size=input_size,
            hidden_sizes=hidden,
            latent_size=latent_dim,
            num_levels=int(cfg["num_layers"]),
            code_book_sizes=cfg["code_book_sizes"],
            dropout=float(cfg["dropout"]),
            decay=0.99,
            loss_type="mse",
            latent_loss_weight=beta,
            skew_top_k=cfg.get("skew_top_k", 15),
            skew_share=float(cfg.get("skew_share", 0.9)),
        )

    if model_type == "balanced" or "code_book_sizes" in cfg:
        # BalancedRQVAE handles both balanced and naive (huge capacity_ratio)
        # variants; its capacity_ratio becomes non-binding for naive configs.
        return BalancedRQVAE(
            input_size=input_size,
            hidden_sizes=hidden,
            latent_size=latent_dim,
            num_levels=int(cfg["num_layers"]),
            code_book_sizes=cfg["code_book_sizes"],
            dropout=float(cfg["dropout"]),
            decay=0.99,
            loss_type="mse",
            latent_loss_weight=beta,
            capacity_ratio=float(cfg.get("capacity_ratio", 1.2)),
        )

    # Plain RQVAE (e.g. quantization/rqvae_user_config.yaml)
    return RQVAE(
        input_size=input_size,
        hidden_sizes=hidden,
        latent_size=latent_dim,
        num_levels=int(cfg["num_layers"]),
        codebook_size=int(cfg["code_book_size"]),
        dropout=float(cfg["dropout"]),
        decay=0.99,
        loss_type="mse",
        latent_loss_weight=beta,
    )


# ---------------------------------------------------------------------- main

def main():
    parser = argparse.ArgumentParser(
        description="Dump RQ-VAE encoder latent z_e for user vectors."
    )
    parser.add_argument("--category", type=str, default="Beauty")
    parser.add_argument("--model-type", type=str, default="sinkhorn",
                        choices=list(MODEL_TYPES),
                        help="sinkhorn = SinkhornRQVAE; balanced = BalancedRQVAE; "
                             "naive = capacity-unconstrained RQ-VAE ablation; "
                             "skewed = SkewedRQVAE (anti-balanced quotas).")
    parser.add_argument(
        "--config", type=str, default=None,
        help="YAML config used during training (must match ckpt architecture). "
             "Default depends on --model-type."
    )
    parser.add_argument("--ckpt", type=str, default=None,
                        help="Path to .pth checkpoint.  Auto-detected if omitted.")
    parser.add_argument("--input", type=str, default=None,
                        help="user_pca_embeddings_{d}d.npy or user_embeddings.json. "
                             "Auto-detected if omitted.")
    parser.add_argument("--out-dir", type=str, default=None,
                        help="Directory to write .npy and .json.  "
                             "Defaults to /root/autodl-tmp/SCRec_latent or cache/.")
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--device", type=str, default=None,
                        help="e.g. 'cuda:0' or 'cpu'.  Auto-detected if omitted.")
    args = parser.parse_args()

    model_type = args.model_type
    config_path = args.config or DEFAULT_CONFIGS[model_type]

    # ── config ──────────────────────────────────────────────────────────────
    with open(config_path, "r", encoding="utf-8") as f:
        full_cfg = yaml.safe_load(f)
    cfg = full_cfg["RQ-VAE"]
    category = args.category
    pca_dim = int(full_cfg.get("data_processing", {}).get("pca_dim", 512) or 512)

    # ── paths ───────────────────────────────────────────────────────────────
    ckpt_path = Path(args.ckpt) if args.ckpt else _default_ckpt(category, model_type)
    if not ckpt_path.exists():
        raise SystemExit(f"[ERROR] checkpoint not found: {ckpt_path}\n"
                         f"        pass --ckpt explicitly or train first.")

    out_dir = Path(args.out_dir) if args.out_dir else _default_out_dir(category, model_type)
    out_dir.mkdir(parents=True, exist_ok=True)

    latent_dim = int(cfg["latent_dim"])
    out_npy = out_dir / f"user_latent_z{latent_dim}d.npy"
    out_ids = out_dir / f"user_latent_z{latent_dim}d_user_ids.json"

    # ── device ──────────────────────────────────────────────────────────────
    if args.device:
        device = torch.device(args.device)
    elif torch.cuda.is_available():
        device = torch.device("cuda:0")
    else:
        device = torch.device("cpu")

    print(f"[SETUP] category={category}  model_type={model_type}  device={device}")
    print(f"[SETUP] config : {config_path}")
    print(f"[SETUP] ckpt   : {ckpt_path}")
    print(f"[SETUP] out_dir: {out_dir}")

    # ── data (same loading path as training, preserves row alignment) ───────
    input_path = resolve_input(category, args.input, pca_dim)
    drop_pad_row = full_cfg.get("data_processing", {}).get("drop_pad_row", True)
    print(f"[DATA ] input  : {input_path}")
    user_ids, x = load_user_matrix(input_path, category, drop_pad_row=drop_pad_row)
    print(f"[DATA ] matrix : {x.shape}  users={len(user_ids)}")
    if len(user_ids) != x.shape[0]:
        raise SystemExit("[ERROR] user id / embedding count mismatch")

    # ── model ───────────────────────────────────────────────────────────────
    model = build_model(model_type, cfg, x.shape[1], latent_dim).to(device)
    model.load_state_dict(torch.load(str(ckpt_path), map_location=device))
    model.eval()
    print(f"[MODEL] loaded  latent_dim={latent_dim}  code_shape={model.code_shape}")

    # ── encode: z_e = encoder(x) ────────────────────────────────────────────
    loader = DataLoader(
        TensorDataset(torch.from_numpy(x)),
        batch_size=args.batch_size,
        shuffle=False,
    )
    z_chunks = []
    with torch.no_grad():
        for (batch,) in tqdm(loader, desc="  Encoding z_e"):
            z_chunks.append(model.encode(batch.to(device)).cpu())
    z_t = torch.cat(z_chunks)                            # [N, latent_dim] on cpu
    z = z_t.numpy().astype(np.float32)
    print(f"[ENCODE] z shape: {z.shape}")

    # ── residuals: r_d = z_e - sum(q_0..q_{d-1}) ──────────────────────────
    print("[RESID] quantizing z_e to recover per-layer residuals ...")
    with torch.no_grad():
        z_gpu = z_t.to(device)
        quant_list, _ = model.quantizer.quantize(z_gpu)
        del z_gpu
    n_levels = len(model.code_shape)
    for d in range(1, n_levels):
        r = (z_t - quant_list[d - 1].cpu()).numpy().astype(np.float32)
        r_path = out_dir / f"user_residual_before_layer{d}_{latent_dim}d.npy"
        np.save(str(r_path), r)
        print(f"[SAVE] residual (layer-{d} assignment input): {r_path}  "
              f"({r.nbytes / 1e6:.1f} MB)")
    del quant_list

    # ── save ────────────────────────────────────────────────────────────────
    np.save(str(out_npy), z)
    with open(str(out_ids), "w", encoding="utf-8") as f:
        json.dump(user_ids, f)

    print(f"[SAVE] vectors : {out_npy}  ({z.nbytes / 1e6:.1f} MB)")
    print(f"[SAVE] user ids: {out_ids}")
    print(f"[DONE] rows align with the user codebook JSON keys")


if __name__ == "__main__":
    main()
