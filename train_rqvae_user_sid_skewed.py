#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Train a user-level Skewed (anti-balanced) RQ-VAE and export user SIDs.

Opposite of ``train_rqvae_user_sid_balanced.py``: instead of a uniform
capacity cap per code, a small number of dominant codes (``skew_top_k``) are
forced to absorb ``skew_share`` of the samples while the rest share the
leftover.

Consumes the artifacts of ``preprocess/encode_users.py``:
    cache/AmazonReviews2014/{category}/processed/
        user_pca_embeddings_{d}d.npy   (preferred)
        user_embeddings.json           (fallback)

Produces:
    ckpt/{category}/rqvae/rqvae-{category}-user-skewed.pth
    cache/AmazonReviews2014/{category}/codebook/codebook-user-skewed.json
        {user_id: [c0, c1, c2, c3, c4, c5]}
    cache/AmazonReviews2014/{category}/codebook/codebook-user-skewed-stats.json

Example
-------
    python3 train_rqvae_user_sid_skewed.py --category Beauty \\
        --config quantization/rqvae_user_skewed_config.yaml
"""

import argparse
import json
import logging
import os
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from quantization.rqvae.rqvae_skewed import (  # noqa: E402
    SkewedRQVAE,
    generate_codebook_skewed,
)
from quantization.utils import set_weight_decay  # noqa: E402
from train_rqvae_user_sid import (  # noqa: E402  reuse existing helpers
    compute_code_stats,
    load_id2user,
    load_user_matrix,
    resolve_input,
)


# ---------------------------------------------------------------------------
# Training helpers
# ---------------------------------------------------------------------------

def _train_epoch(model, dataloader, optimizer, beta, flag_eval=False):
    model.eval() if flag_eval else model.train()
    total_loss = total_rec = total_commit = 0.0

    for (x_batch,) in dataloader:
        if not flag_eval:
            optimizer.zero_grad()

        with torch.set_grad_enabled(not flag_eval):
            recon_x, commitment_loss, _ = model(x_batch)
            rec_loss = F.mse_loss(recon_x, x_batch, reduction="mean")
            loss = rec_loss + beta * commitment_loss

        if not flag_eval:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        total_loss += loss.item()
        total_rec += rec_loss.item()
        total_commit += commitment_loss.item()

    n = len(dataloader)
    return total_loss / n, total_rec / n, total_commit / n


def train_skewed_rqvae(model: SkewedRQVAE, x: np.ndarray, device, config: dict):
    model.to(device)
    cfg = config["RQ-VAE"]
    batch_size = cfg["batch_size"]
    num_epochs = cfg["epochs"]
    beta = cfg["beta"]
    lr = cfg["lr"]

    optimizer = getattr(torch.optim, cfg["optimizer"])(model.parameters(), lr=lr)
    if cfg.get("weight_decay", 0.0):
        set_weight_decay(optimizer, cfg["weight_decay"])

    x_train, x_val = train_test_split(x, test_size=0.05, random_state=42)
    x_train = torch.tensor(x_train, dtype=torch.float32).to(device)
    x_val   = torch.tensor(x_val,   dtype=torch.float32).to(device)

    train_loader = DataLoader(TensorDataset(x_train), batch_size=batch_size, shuffle=True)
    val_loader   = DataLoader(TensorDataset(x_val),   batch_size=batch_size, shuffle=False)

    n_eval_interval = 20
    for epoch in tqdm(range(num_epochs), desc="Training Skewed RQ-VAE"):
        _train_epoch(model, train_loader, optimizer, beta, flag_eval=False)

        if (epoch + 1) % n_eval_interval == 0:
            val_loss, val_rec, val_commit = _train_epoch(
                model, val_loader, None, beta, flag_eval=True
            )
            logging.info(
                f"[VAL] epoch={epoch+1}  loss={val_loss:.3e}  "
                f"rec={val_rec:.3e}  commit={val_commit:.3e}"
            )

    logging.info("[TRAINING] Training complete.")


# ---------------------------------------------------------------------------
# Per-layer distribution stats (printed to console)
# ---------------------------------------------------------------------------

def print_layer_assignment_stats(codebook_path: Path, num_levels: int, code_shape: list):
    """Read the exported codebook JSON and print the per-layer occupancy table."""
    with open(codebook_path, "r", encoding="utf-8") as f:
        cb = json.load(f)

    all_codes = np.array(list(cb.values()), dtype=np.int64)   # [N, L]
    N = all_codes.shape[0]

    print("\n" + "=" * 74)
    print(f"  Skewed codebook assignment stats  (N={N} users)")
    print("=" * 74)
    print(
        f"  {'Layer':<6} {'K':<6} {'ideal':>8} {'max':>7} {'median':>8} "
        f"{'max/id':>8} {'med/id':>8} {'empty':>6}"
    )
    print("-" * 74)

    empty_report = []   # [(layer_idx, K, [code ids with 0 users])]

    for layer_idx in range(num_levels):
        K = code_shape[layer_idx]
        col = all_codes[:, layer_idx]
        counts = np.bincount(col, minlength=K)

        ideal    = N / K
        c_max    = int(counts.max())
        c_median = float(np.median(counts))
        empty_idxs = np.flatnonzero(counts == 0)
        if empty_idxs.size:
            empty_report.append((layer_idx, K, empty_idxs.tolist()))

        print(
            f"  {layer_idx:<6} {K:<6} {ideal:>8.1f} {c_max:>7d} {c_median:>8.1f} "
            f"{c_max/ideal:>8.3f} {c_median/ideal:>8.3f} {empty_idxs.size:>6d}"
        )

    print("=" * 74)

    if empty_report:
        print("  Empty codes   (code id -> 0 assigned users):")
        for layer_idx, K, idxs in empty_report:
            shown = idxs if len(idxs) <= 24 else idxs[:24]
            tail = "" if len(idxs) <= 24 else f" ... (+{len(idxs) - 24} more)"
            print(f"    layer {layer_idx}  K={K}  {len(idxs)}/{K} empty: {shown}{tail}")
        print()
    else:
        print("  Empty codes: none -- every code of every layer has >= 1 user.\n")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Train a user-level Skewed (anti-balanced) RQ-VAE (user Semantic ID)"
    )
    parser.add_argument(
        "--config", type=str, default="quantization/rqvae_user_skewed_config.yaml"
    )
    parser.add_argument("--category", type=str, default=None,
                        help="Override config dataset.name")
    parser.add_argument("--input", type=str, default=None,
                        help="user_pca_embeddings_{d}d.npy or user_embeddings.json")
    parser.add_argument("--emb-index", type=int, default=0,
                        help="Vector index when --input is a dict JSON")
    parser.add_argument("--codebook-name", type=str,
                        default="codebook-user-skewed.json")
    parser.add_argument("--model-name", type=str, default=None)
    parser.add_argument("--keep-pad-row", action="store_true",
                        help="Keep the zero [PAD] row 0 (default: drop)")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    category = args.category or config["dataset"]["name"]
    config["dataset"]["name"] = category
    drop_pad_row = config.get("data_processing", {}).get("drop_pad_row", True)
    if args.keep_pad_row:
        drop_pad_row = False

    # ── logging ────────────────────────────────────────────────────────────
    log_dir = Path("logs") / "rqvae" / category
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"training_user_skewed_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        filename=str(log_path),
        filemode="a",
    )
    root_logger = logging.getLogger()
    console = logging.StreamHandler()
    console.setFormatter(logging.Formatter("%(asctime)s - %(levelname)s - %(message)s"))
    root_logger.addHandler(console)

    device = torch.device(config.get("training", {}).get("device", "cuda:0"))
    logging.info(f"[SETUP] category={category}  device={device}  log={log_path}")

    # ── data ───────────────────────────────────────────────────────────────
    pca_dim = int(config.get("data_processing", {}).get("pca_dim", 512) or 512)
    explicit_input = args.input or config.get("data_processing", {}).get("embedding_file")
    input_path = resolve_input(category, explicit_input, pca_dim)
    logging.info(f"[DATA] input: {input_path}")

    user_ids, x = load_user_matrix(input_path, category, drop_pad_row, args.emb_index)
    logging.info(f"[DATA] matrix={x.shape}  users={len(user_ids)}")
    if len(user_ids) != x.shape[0]:
        raise SystemExit("[ERROR] user id / embedding count mismatch")

    # ── model ──────────────────────────────────────────────────────────────
    cfg = config["RQ-VAE"]
    code_book_sizes = cfg["code_book_sizes"]   # list, e.g. [32, 64, 128, 128, 256, 256]
    num_levels = cfg["num_layers"]
    skew_top_k = cfg.get("skew_top_k", 15)
    skew_share = float(cfg.get("skew_share", 0.9))

    model = SkewedRQVAE(
        input_size=x.shape[1],
        hidden_sizes=list(cfg["hidden_dim"]),
        latent_size=cfg["latent_dim"],
        num_levels=num_levels,
        code_book_sizes=code_book_sizes,
        dropout=cfg["dropout"],
        decay=0.99,
        loss_type="mse",
        latent_loss_weight=cfg["beta"],
        skew_top_k=skew_top_k,
        skew_share=skew_share,
    )
    total_combos = 1
    for k in (code_book_sizes if isinstance(code_book_sizes, list) else [code_book_sizes] * num_levels):
        total_combos *= k
    logging.info(
        f"[MODEL] input_dim={x.shape[1]}  layers={num_levels}  "
        f"code_book_sizes={code_book_sizes}  "
        f"skew_top_k={model.skew_top_k}  skew_share={skew_share}  "
        f"sid_combinations={total_combos}"
    )

    # ── train ──────────────────────────────────────────────────────────────
    train_skewed_rqvae(model, x, device, config)

    # ── save model ─────────────────────────────────────────────────────────
    model_name = args.model_name or f"rqvae-{category}-user-skewed.pth"
    ckpt_dir = Path("ckpt") / category / "rqvae"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / model_name
    torch.save(model.state_dict(), str(ckpt_path))
    logging.info(f"[SAVE] model: {ckpt_path}")

    # ── global skewed codebook encoding ────────────────────────────────────
    codebook_dir = Path("cache") / "AmazonReviews2014" / category / "codebook"
    codebook_dir.mkdir(parents=True, exist_ok=True)
    codebook_path = codebook_dir / args.codebook_name

    generate_codebook_skewed(
        model=model,
        embeddings=torch.from_numpy(x),
        entity_ids=user_ids,
        device=device,
        codebook_path=str(codebook_path),
        batch_size=cfg["batch_size"],
        skew_top_k=skew_top_k,
        skew_share=skew_share,
    )

    # ── per-layer assignment stats ──────────────────────────────────────────
    code_shape = model.code_shape
    print_layer_assignment_stats(codebook_path, num_levels, code_shape)

    # ── collision / entropy diagnostics (reuse existing helper) ────────────
    with open(codebook_path, "r", encoding="utf-8") as f:
        cb_dict = json.load(f)
    codes_np = np.array([cb_dict[u] for u in user_ids], dtype=np.int64)
    stats = compute_code_stats(user_ids, codes_np, code_shape)
    stats.update({
        "category": category,
        "input": str(input_path),
        "model": str(ckpt_path),
        "codebook": str(codebook_path),
        "input_dim": int(x.shape[1]),
        "code_book_sizes": code_shape,
        "skew_top_k": model.skew_top_k,
        "skew_share": skew_share,
    })
    stats_path = codebook_dir / f"{codebook_path.stem}-stats.json"
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)

    logging.info(
        f"[STATS] unique SID: {stats['n_unique_sid']}/{stats['n_users']} "
        f"(collision {stats['collision_rate']:.2%})"
    )


if __name__ == "__main__":
    main()
