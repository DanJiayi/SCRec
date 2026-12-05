#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Train a user-level RQ-VAE and export user Semantic IDs (Plan C).

Consumes the artifacts of ``preprocess/encode_users.py``:
    cache/AmazonReviews2014/{category}/processed/
        user_pca_embeddings_{d}d.npy   (preferred)
        user_embeddings.json           (fallback, emb_index=0)

Produces:
    ckpt/{dataset}/rqvae/rqvae-{dataset}-user.pth
    cache/AmazonReviews2014/{dataset}/codebook/codebook-user.json
        {user_asin: [c1, c2, ..., cL]}
    cache/AmazonReviews2014/{dataset}/codebook/codebook-user-stats.json
        collision rate + per-layer codebook utilisation / entropy, which is
        the quickest sanity check on whether the user embedding manifold is
        quantisation-friendly.

Example
-------
    python3 train_rqvae_user_sid.py --category Beauty \
        --config quantization/rqvae_user_config.yaml
"""

import argparse
import json
import logging
import math
import os
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import yaml

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from quantization.rqvae.rqvae import RQVAE  # noqa: E402
from train_rqvae_from_emb import (  # noqa: E402
    generate_codebook,
    load_item_embeddings_from_json,
    train_rqvae,
)


# ------------------------------------------------------------------ io helpers

def processed_dir_for(category: str) -> Path:
    return Path("cache/AmazonReviews2014") / category / "processed"


def load_id2user(category: str):
    path = processed_dir_for(category) / "id_mapping.json"
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f).get("id2user")


def resolve_input(category: str, explicit: str = None, pca_dim: int = 512) -> Path:
    processed_dir = processed_dir_for(category)
    if explicit:
        path = Path(explicit)
        if not path.exists():
            raise SystemExit(f"[ERROR] input not found: {path}")
        return path

    candidates = sorted(processed_dir.glob("user_pca_embeddings_*d.npy"))
    if candidates:
        preferred = processed_dir / f"user_pca_embeddings_{pca_dim}d.npy"
        return preferred if preferred.exists() else candidates[0]

    json_path = processed_dir / "user_embeddings.json"
    if json_path.exists():
        return json_path

    raise SystemExit(
        f"[ERROR] no user embeddings under {processed_dir}. "
        "Run `python3 preprocess/encode_users.py --category "
        f"{category}` first."
    )


def load_user_matrix(path: Path, category: str, drop_pad_row: bool, emb_index: int = 0):
    """-> (user_ids: list[str], x: np.ndarray[float32, (N, D)], dropped: int)"""
    if path.suffix == ".npy":
        matrix = np.load(path).astype(np.float32)
        id2user = load_id2user(category)
        if id2user is None:
            raise SystemExit("[ERROR] id_mapping.json is required to align .npy rows")

        user_ids = list(id2user)  # row i -> user_ids[i], user_ids[0] == '[PAD]'
        if drop_pad_row:
            matrix = matrix[1:]
            user_ids = user_ids[1:]

        # missing users were stored as zero rows by encode_users.py -> drop them
        valid = matrix.any(axis=1)
        dropped = int((~valid).sum())
        if dropped:
            print(f"[INFO] dropping {dropped} zero rows (users without history)")
        matrix = matrix[valid]
        user_ids = [u for u, keep in zip(user_ids, valid) if keep]
        return user_ids, matrix

    user_ids, matrix = load_item_embeddings_from_json(str(path), emb_index)
    valid = matrix.any(axis=1)
    dropped = int((~valid).sum())
    if dropped:
        print(f"[INFO] dropping {dropped} zero rows")
        user_ids = [u for u, keep in zip(user_ids, valid) if keep]
        matrix = matrix[valid]
    return user_ids, matrix.astype(np.float32)


# ------------------------------------------------------------------ diagnostics

def _entropy(counts: np.ndarray) -> float:
    p = counts[counts > 0] / counts.sum()
    return float(-(p * np.log(p)).sum())


def compute_code_stats(user_ids, codes: np.ndarray, code_shape, capacity_ratio: float = 1.2) -> dict:
    """Prefix-level (SID) statistics + per-layer codebook occupancy.

    FIX (vs. the previous version): ``codebook_utilisation`` used to be divided
    by ``max(code_shape)``, which produced meaningless >100% values for every
    depth beyond the first one.  It is now::

        n_distinct_prefix / vocab_size(depth),  vocab_size(depth) = prod(code_shape[:depth])

    Additionally, ``per_layer`` reports the occupancy of *each* codebook
    (computed from ``codes[:, i]``) with the metrics that actually describe
    balance: ``max/median/min_over_ideal`` and the coefficient of variation.
    ``max_over_ideal`` alone is NOT informative -- it just echoes
    ``capacity_ratio`` whenever the capacity fix-up binds.
    """
    n, n_layers = codes.shape
    if isinstance(code_shape, int):
        code_shape = [int(code_shape)] * n_layers
    code_shape = [int(k) for k in code_shape]
    if len(code_shape) != n_layers:
        raise ValueError(f"code_shape={code_shape} incompatible with codes.shape={codes.shape}")

    joined = ["-".join(map(str, row)) for row in codes]
    unique = len(set(joined))

    # ---------------- prefix-level statistics (cumulative vocabulary) ----------------
    layers = []
    vocab_size = 1
    for depth in range(1, n_layers + 1):
        vocab_size *= code_shape[depth - 1]
        prefixes = ["-".join(map(str, row[:depth])) for row in codes]
        values, counts = np.unique(prefixes, return_counts=True)
        layers.append({
            "depth": depth,
            "k": code_shape[depth - 1],
            "vocab_size": int(vocab_size),
            "n_distinct_prefix": int(len(values)),
            "n_distinct_ratio": round(float(len(values) / n), 6),
            # distinct prefixes / theoretical prefix space at this depth
            "codebook_utilisation": round(float(len(values) / vocab_size), 6),
            # distinct prefixes / this layer's own codebook size
            "layer_utilisation": round(float(len(values) / code_shape[depth - 1]), 6),
            "entropy": round(_entropy(counts), 4),
            "max_entropy": round(float(math.log(len(values))), 4) if len(values) > 1 else 0.0,
            "max_prefix_share": round(float(counts.max() / n), 4),
        })

    # ---------------- per-layer code occupancy (balancing diagnostics) -------------
    # Derived from codes[:, i] so it describes codebook i itself, not the
    # cumulative prefix distribution above.
    per_layer = []
    for i in range(n_layers):
        k = code_shape[i]
        counts = np.bincount(codes[:, i], minlength=k)
        ideal = n / k
        cap = math.ceil(capacity_ratio * ideal)
        per_layer.append({
            "layer": i,
            "k": k,
            "ideal": round(float(ideal), 4),
            "capacity": int(cap),
            "capacity_over_ideal": round(float(cap / ideal), 4),
            "max": int(counts.max()),
            "min": int(counts.min()),
            "median": float(np.median(counts)),
            "mean": round(float(counts.mean()), 4),
            "std": round(float(counts.std()), 4),
            # the metrics that actually describe balance
            "max_over_ideal": round(float(counts.max() / ideal), 4),
            "median_over_ideal": round(float(np.median(counts) / ideal), 4),
            "min_over_ideal": round(float(counts.min() / ideal), 4),
            "cv": round(float(counts.std() / counts.mean()), 4),
            "n_empty": int((counts == 0).sum()),
            "n_at_capacity": int((counts >= cap).sum()),
        })

    return {
        "n_users": int(n),
        "n_layers": int(n_layers),
        "code_shape": code_shape,
        "capacity_ratio": float(capacity_ratio),
        "n_unique_sid": int(unique),
        "collision_rate": round(float((n - unique) / n), 6),
        "layers": layers,
        "per_layer": per_layer,
    }


def load_codes_from_codebook(codebook_path: Path, user_ids) -> np.ndarray:
    """Read the exported codebook back and align rows with ``user_ids``."""
    with open(codebook_path, "r", encoding="utf-8") as f:
        codebook = json.load(f)
    missing = [u for u in user_ids if u not in codebook]
    if missing:
        raise SystemExit(f"[ERROR] {len(missing)} users missing in {codebook_path}")
    return np.asarray([codebook[u] for u in user_ids], dtype=np.int64)


# ------------------------------------------------------------------ main

def main():
    parser = argparse.ArgumentParser(description="Train a user-level RQ-VAE (user Semantic ID)")
    parser.add_argument("--config", type=str, default="quantization/rqvae_user_config.yaml")
    parser.add_argument("--category", type=str, default=None, help="Override config dataset.name")
    parser.add_argument("--input", type=str, default=None,
                        help="user_pca_embeddings_{d}d.npy or user_embeddings.json")
    parser.add_argument("--emb-index", type=int, default=0,
                        help="Vector index when --input is a dict JSON")
    parser.add_argument("--codebook-name", type=str, default="codebook-user.json")
    parser.add_argument("--model-name", type=str, default=None)
    parser.add_argument("--keep-pad-row", action="store_true",
                        help="Keep the zero [PAD] row 0 in training (default: drop)")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    category = args.category or config["dataset"]["name"]
    config["dataset"]["name"] = category
    drop_pad_row = config.get("data_processing", {}).get("drop_pad_row", True)
    if args.keep_pad_row:
        drop_pad_row = False

    # ---------------- logging ----------------
    log_dir = Path("logs") / "rqvae" / category
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"training_user_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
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

    # ---------------- data ----------------
    pca_dim = int(config.get("data_processing", {}).get("pca_dim", 512) or 512)
    explicit_input = args.input or config.get("data_processing", {}).get("embedding_file")
    input_path = resolve_input(category, explicit_input, pca_dim)
    logging.info(f"[DATA] input: {input_path}")

    user_ids, x = load_user_matrix(input_path, category, drop_pad_row, args.emb_index)
    logging.info(f"[DATA] matrix={x.shape}  users={len(user_ids)}")
    if len(user_ids) != x.shape[0]:
        raise SystemExit("[ERROR] user id / embedding count mismatch")

    # ---------------- model ----------------
    cfg = config["RQ-VAE"]
    model = RQVAE(
        x.shape[1],
        cfg["hidden_dim"],
        cfg["latent_dim"],
        cfg["num_layers"],
        cfg["code_book_size"],
        cfg["dropout"],
        latent_loss_weight=cfg["beta"],
    )
    logging.info(
        f"[MODEL] input_dim={x.shape[1]} layers={cfg['num_layers']} "
        f"codebook={cfg['code_book_size']} "
        f"-> sid combinations={cfg['code_book_size'] ** cfg['num_layers']}"
    )

    # ---------------- train ----------------
    train_rqvae(model, x, device, config)

    # ---------------- save ----------------
    model_name = args.model_name or f"rqvae-{category}-user.pth"
    ckpt_dir = Path("ckpt") / category / "rqvae"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / model_name
    torch.save(model.state_dict(), str(ckpt_path))
    logging.info(f"[SAVE] model: {ckpt_path}")

    codebook_dir = Path("cache") / "AmazonReviews2014" / category / "codebook"
    codebook_path = codebook_dir / args.codebook_name
    generate_codebook(
        model,
        torch.from_numpy(x),
        user_ids,
        config,
        device,
        str(codebook_path),
    )

    # ---------------- diagnostics ----------------
    codes = load_codes_from_codebook(codebook_path, user_ids)
    stats = compute_code_stats(user_ids, codes, cfg["code_book_size"])
    stats.update({
        "category": category,
        "input": str(input_path),
        "model": str(ckpt_path),
        "codebook": str(codebook_path),
        "input_dim": int(x.shape[1]),
    })
    stats_path = codebook_dir / "codebook-user-stats.json"
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)

    logging.info(f"[STATS] unique SID: {stats['n_unique_sid']}/{stats['n_users']} "
                 f"(collision {stats['collision_rate']:.2%})")
    for layer in stats["layers"]:
        logging.info(
            f"[STATS] depth={layer['depth']:<2d} distinct_prefix={layer['n_distinct_prefix']:<6d} "
            f"usage={layer['codebook_utilisation']:.1%} "
            f"entropy={layer['entropy']:.3f}/{layer['max_entropy']:.3f} "
            f"max_share={layer['max_prefix_share']:.3f}"
        )
    for lay in stats["per_layer"]:
        logging.info(
            f"[BALANCE] layer={lay['layer']:<2d} K={lay['k']:<4d} ideal={lay['ideal']:<8.1f} "
            f"max={lay['max']:<5d} min={lay['min']:<5d} median={lay['median']:<7.1f} "
            f"median/ideal={lay['median_over_ideal']:.3f} min/ideal={lay['min_over_ideal']:.3f} "
            f"cv={lay['cv']:.3f} empty={lay['n_empty']} at_cap={lay['n_at_capacity']}"
        )
    logging.info(f"[DONE] stats: {stats_path}")
    logging.info(f"[DONE] codebook: {codebook_path}")


if __name__ == "__main__":
    main()
