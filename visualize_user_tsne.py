#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""t-SNE (or UMAP) projection of user vectors, colored by a user-SID layer.

Data sources
------------
    cache/AmazonReviews2014/{category}/processed/
        user_pca_embeddings_{d}d.npy   (preferred, row 0 = zero [PAD] row)
        user_embeddings.sent_emb + user_embeddings_meta.json  (fallback)
        id_mapping.json                (id2user, index 0 = '[PAD]')
    cache/AmazonReviews2014/{category}/codebook/
        codebook-user-sinkhorn.json    ({user_asin: [c0, ..., c5]})

Row alignment: row `i` of the vector matrix == user id `i` == `id2user[i]`.
The first SID digit (`--layer 0`) is the 32-way crowd key used by MLoRA, so the
default figure is a sanity check of whether Sinkhorn's 32 crowds are already
separable in the raw user-vector space.

Example
-------
    python3 visualize_user_tsne.py --category Beauty --layer 0 --per-class 400
    # -> debug_embeddings/tsne_user_sid0_Beauty.png (+ *_coords.npz)

    python3 visualize_user_tsne.py --use-umap 1 --category Beauty --layer 0
    # -> debug_embeddings/umap_user_sid0_Beauty.png
"""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")          # headless servers: always render to file
import matplotlib.pyplot as plt
import numpy as np


# --------------------------------------------------------------------------- io

def load_user_matrix(category: str, cache_dir: str, vec_dim: int):
    """Return (matrix [n_rows, D], source description)."""
    processed = Path(cache_dir) / "AmazonReviews2014" / category / "processed"

    cand = processed / f"user_pca_embeddings_{int(vec_dim)}d.npy"
    if not cand.exists():
        cands = sorted(processed.glob("user_pca_embeddings_*d.npy"))
        if cands:
            cand = cands[0]
    if cand.exists():
        return np.load(cand), str(cand)

    meta_path = processed / "user_embeddings_meta.json"
    sent_emb = processed / "user_embeddings.sent_emb"
    if meta_path.exists() and sent_emb.exists():
        raw_dim = int(json.loads(meta_path.read_text(encoding="utf-8")).get("raw_dim", 0))
        if raw_dim > 0:
            flat = np.fromfile(sent_emb, dtype=np.float32)
            if flat.size % raw_dim == 0:
                return flat.reshape(-1, raw_dim), str(sent_emb)

    raise SystemExit(
        f"[ERROR] no user vector file under {processed}\n"
        f"        run: python3 preprocess/encode_users.py --category {category} --pca-dim {vec_dim}"
    )


def load_layer_codes(category: str, cache_dir: str, codebook_name: str, layer: int):
    """Return (codes [n_users] int64, -1 = missing, codebook path, missing, bad_len)."""
    base = Path(cache_dir) / "AmazonReviews2014" / category
    id2user = json.loads(
        (base / "processed" / "id_mapping.json").read_text(encoding="utf-8"))["id2user"]
    codebook_path = base / "codebook" / codebook_name
    if not codebook_path.exists():
        raise SystemExit(
            f"[ERROR] user SID codebook not found: {codebook_path}\n"
            f"        run: python3 train_rqvae_user_sid_sinkhorn.py --category {category}"
        )
    codebook = json.loads(codebook_path.read_text(encoding="utf-8"))

    codes = np.full(len(id2user), -1, dtype=np.int64)
    n_missing = n_bad_len = 0
    for uid, user_asin in enumerate(id2user):
        entry = codebook.get(user_asin)
        if entry is None:
            n_missing += 1          # [PAD] row or user never encoded
            continue
        if len(entry) <= layer:
            n_bad_len += 1           # SID length mismatch, tokenizer skips these too
            continue
        codes[uid] = int(entry[layer])
    return codes, str(codebook_path), n_missing, n_bad_len


# ---------------------------------------------------------------------- helpers

def subsample_per_class(idx: np.ndarray, labels: np.ndarray, per_class: int, rng):
    """Cap the number of points per SID code so no single crowd dominates the plot."""
    if per_class <= 0:
        return idx
    keep = []
    for code in np.unique(labels[idx]):
        sub = idx[labels[idx] == code]
        if sub.size > per_class:
            sub = rng.choice(sub, size=per_class, replace=False)
        keep.append(sub)
    return np.sort(np.concatenate(keep))


def reduce_2d(X: np.ndarray, method: str, perplexity: float, n_iter: int, seed: int):
    """Project [N, D] to [N, 2]; returns (Z, description)."""
    if method == "umap":
        try:
            import umap  # noqa: WPS433 - optional dependency
        except ImportError:
            raise SystemExit("[ERROR] --method umap needs: pip install umap-learn")
        reducer = umap.UMAP(n_components=2, random_state=seed, n_neighbors=15,
                            min_dist=0.1, metric="cosine")
        return reducer.fit_transform(X), f"UMAP (KL n/a)"

    from sklearn.manifold import TSNE

    # sklearn requires 3 * perplexity < n_samples
    if X.shape[0] <= 3 * perplexity:
        perplexity = max(2.0, (X.shape[0] - 1) / 3.0)
        print(f"[TSNE] too few points, perplexity lowered to {perplexity:.1f}")
    tsne = TSNE(
        n_components=2,
        perplexity=perplexity,
        learning_rate="auto",
        init="pca",
        max_iter=n_iter,
        random_state=seed,
        n_jobs=-1,
    )
    Z = tsne.fit_transform(X)
    return Z, f"t-SNE (KL={tsne.kl_divergence_:.4f})"


def discrete_colors(k: int) -> np.ndarray:
    """k visually distinct colors; layer codes are categorical, not ordinal."""
    pool = np.vstack([
        plt.get_cmap("tab20")(np.linspace(0, 1, 20)),
        plt.get_cmap("tab20b")(np.linspace(0, 1, 20)),
        plt.get_cmap("tab20c")(np.linspace(0, 1, 20)),
    ])
    if k <= pool.shape[0]:
        return pool[:k]
    return plt.get_cmap("hsv")(np.linspace(0, 1, k, endpoint=False))


# ------------------------------------------------------------------------- main

def main():
    parser = argparse.ArgumentParser(
        description="Project user vectors to 2D and color them by a user-SID layer."
    )
    parser.add_argument("--category", type=str, default="Beauty")
    parser.add_argument("--cache-dir", type=str, default="cache")
    parser.add_argument("--codebook-name", type=str,
                        default="codebook-user-sinkhorn.json")
    parser.add_argument("--layer", type=int, default=0,
                        help="Which SID digit to use as the color (0 = 32 crowds).")
    parser.add_argument("--vec-dim", type=int, default=512,
                        help="Prefer user_pca_embeddings_{d}d.npy")
    parser.add_argument("--method", type=str, default="tsne", choices=["tsne", "umap"],
                        help="Projection backend. Prefer --use-umap for the 1/0 switch.")
    parser.add_argument("--use-umap", type=int, default=0, choices=[0, 1],
                        help="1 = use UMAP instead of t-SNE (overrides --method).")
    parser.add_argument("--perplexity", type=float, default=30.0)
    parser.add_argument("--n-iter", type=int, default=1000)
    parser.add_argument("--per-class", type=int, default=0,
                        help="Cap points per SID code (0 = keep all).")
    parser.add_argument("--max-points", type=int, default=0,
                        help="Global cap after per-class sampling (0 = keep all).")
    parser.add_argument("--normalize", action="store_true",
                        help="L2-normalize user vectors before projecting.")
    parser.add_argument("--point-size", type=float, default=12.0)
    parser.add_argument("--alpha", type=float, default=0.85)
    parser.add_argument("--no-legend", action="store_true")
    parser.add_argument("--output", type=str, default=None,
                        help="Default: debug_embeddings/{method}_user_sid{layer}_{category}.png")
    args = parser.parse_args()

    # --use-umap 1/0 is the primary switch; --method stays as an explicit fallback
    method = "umap" if args.use_umap else args.method
    rng = np.random.default_rng(42)

    # ---- load ----
    X, vec_src = load_user_matrix(args.category, args.cache_dir, args.vec_dim)
    codes, cb_src, n_missing, n_bad_len = load_layer_codes(
        args.category, args.cache_dir, args.codebook_name, args.layer)
    print(f"[DATA] user vectors {X.shape} <- {vec_src}")
    print(f"[DATA] SID codebook <- {cb_src} "
          f"(missing={n_missing}, bad_len={n_bad_len})")

    if X.shape[0] != codes.shape[0]:
        raise SystemExit(
            f"[ERROR] row count mismatch: vectors {X.shape[0]} vs id2user {codes.shape[0]}")

    # ---- filter: [PAD], users without SID, users with an all-zero vector ----
    uid = np.arange(X.shape[0])
    keep = (uid > 0) & (codes >= 0) & (np.abs(X).sum(axis=1) > 0)
    idx = uid[keep]
    print(f"[FILTER] keep {idx.size}/{X.shape[0]} users "
          f"(dropped {X.shape[0] - idx.size}: [PAD] / no SID / zero vector)")
    if idx.size < 10:
        raise SystemExit("[ERROR] fewer than 10 plottable users; nothing to visualize")

    idx = subsample_per_class(idx, codes, args.per_class, rng)
    if args.max_points > 0 and idx.size > args.max_points:
        idx = np.sort(rng.choice(idx, size=args.max_points, replace=False))

    Xs = np.asarray(X[idx], dtype=np.float32)
    ys = codes[idx]
    if args.normalize:
        Xs = Xs / np.maximum(np.linalg.norm(Xs, axis=1, keepdims=True), 1e-12)
        print("[PREP] L2-normalized user vectors")

    n_codes = int(ys.max()) + 1
    counts = np.bincount(ys, minlength=n_codes)
    print(f"[SID ] layer={args.layer}  codes={n_codes}  points={ys.size}  "
          f"per-code min/max/median={counts.min()}/{counts.max()}/{int(np.median(counts))}")

    # ---- project ----
    print(f"[PROJ] {method} on {Xs.shape} ...")
    Z, proj_desc = reduce_2d(Xs, method, args.perplexity, args.n_iter, 42)
    print(f"[PROJ] done: {proj_desc}")

    # ---- plot ----
    colors = discrete_colors(n_codes)
    out = args.output or f"debug_embeddings/{method}_user_sid{args.layer}_{args.category}.png"
    Path(out).parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(11, 9), dpi=150)
    for code in range(n_codes):
        mask = ys == code
        if not mask.any():
            continue
        ax.scatter(
            Z[mask, 0], Z[mask, 1],
            s=args.point_size, alpha=args.alpha, linewidths=0,
            color=colors[code % len(colors)],
            label=f"c{code} (n={int(mask.sum())})",
            rasterized=ys.size > 5000,      # keep the PNG light for big N
        )

    ax.set_xlabel(f"{method.upper()} 1", fontsize=14)
    ax.set_ylabel(f"{method.upper()} 2", fontsize=14)
    ax.set_title(
        f"{args.category} user vectors  |  color = layer-{args.layer} user SID "
        f"(K={n_codes}, N={ys.size})", fontsize=13)
    ax.grid(True, linestyle="--", linewidth=0.4, alpha=0.4)
    if not args.no_legend:
        ax.legend(fontsize=7, ncol=4, markerscale=1.6, frameon=True,
                  framealpha=0.9, loc="best", title=f"layer-{args.layer} code")
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"[SAVE] figure -> {out}")

    coords_path = out.rsplit(".", 1)[0] + "_coords.npz"
    np.savez(coords_path, z=Z, user_id=idx, code=ys)
    print(f"[SAVE] coords -> {coords_path}")
    print(f"[DONE] {vec_src} | {cb_src} | {proj_desc}")


if __name__ == "__main__":
    main()
