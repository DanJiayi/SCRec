#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Per-crowd balanced re-clustering + t-SNE panels (exploratory analysis).

For EVERY layer-0 crowd (32 of them) this script:
  1. takes the crowd's residual vectors r_d = z_e - sum(q_0..q_{d-1})
     (the exact input Sinkhorn consumed when assigning layer d),
  2. re-clusters them into K clusters *within the crowd* (KMeans centroids,
     then the same Sinkhorn capacity-constrained hard assignment used by
     training, so each cluster gets at most ceil(1.2 * n/K) points),
  3. fits a per-panel t-SNE on the crowd's residuals and colors points by
     the NEW cluster label.

Purpose / interpretation
------------------------
This is an *upper-bound probe* of crowd-internal sub-structure, NOT a
visualization of model outputs: the labels come from a clustering fitted
on the plotted data itself, so "color = cluster" is true by construction.
If panels look far more separated than the global layer-1 SID panels
(visualize_user_tsne_zoom.py), that is evidence the global 64-codebook
does not exploit crowd-internal structure - a motivation for crowd-adaptive
hierarchical assignment. Always caption it as re-clustering.

Outputs
-------
    debug_embeddings/recluster_zoom_{space}{d}_K{K}_{category}.png   (grid)
    debug_embeddings/recluster_zoom_{space}{d}_K{K}_{category}.json  (per-crowd
        cluster-size stats + 256-d kNN purity, for quantitative follow-up)
    debug_embeddings/recluster_coords_K{K}_{category}_sid{S}.npz    (per crowd)

Example
-------
    python3 recluster_zoom_all.py \
        --category Beauty \
        --codebook-name codebook-user-sinkhorn-Dec-09-2225.json \
        --latent-dir /root/autodl-tmp/SCRec_latent/Beauty-Dec-09-2225 \
        --K 64
"""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.cluster import KMeans
from sklearn.neighbors import NearestNeighbors

from quantization.rqvae.rqvae_sinkhorn import sinkhorn_assign

from visualize_user_tsne import (
    _default_latent_dir,
    load_latent_matrix,
    reduce_2d,
    subsample_per_class,
)

# 16 strong colors x 4 markers, identical encoding to visualize_user_tsne_zoom
ZOOM_MARKERS = ["o", "^", "s", "D"]


def zoom_palette(n_colors: int = 16) -> np.ndarray:
    pool = np.vstack([
        plt.get_cmap("tab20")(np.linspace(0, 1, 20))[0::2],
        plt.get_cmap("tab20b")(np.linspace(0, 1, 20))[0::2],
    ])
    return pool[:n_colors]


# --------------------------------------------------------------------- io

def load_residuals(args):
    """Return (X [n_users, D], l0 [n_users], src).

    --space residual: r_{--residual-layer} (default layer 1, z_e - q_0)
    --space latent:   z_e itself (layer-0 assignment input)
    """
    X, user_ids, src = load_latent_matrix(
        args.category, args.latent_dir, args.latent_dim)

    if args.space == "latent":
        return X, src

    base = Path(args.latent_dir) if args.latent_dir else _default_latent_dir(args.category)
    r_path = base / (f"user_residual_before_layer{args.residual_layer}"
                     f"_{args.latent_dim}d.npy")
    if not r_path.exists():
        raise SystemExit(
            f"[ERROR] residual file not found: {r_path}\n"
            f"        run: python3 dump_user_latent.py --category {args.category}")
    return np.load(str(r_path)), str(r_path)


def load_layer0(args):
    """layer-0 code per row of the latent/residual matrix (-1 = missing)."""
    base = Path(args.cache_dir) / "AmazonReviews2014" / args.category
    cb_path = base / "codebook" / args.codebook_name
    if not cb_path.exists():
        raise SystemExit(f"[ERROR] codebook not found: {cb_path}")
    cb = json.loads(cb_path.read_text(encoding="utf-8"))

    ids_path = (Path(args.latent_dir) if args.latent_dir
                else _default_latent_dir(args.category))
    # the user-ids file pairs with the .npy rows (dump_user_latent output)
    ids_file = next(ids_path.glob("user_latent_z*d_user_ids.json"), None)
    if ids_file is None:
        raise SystemExit(f"[ERROR] user-ids json not found under {ids_path}")
    user_ids = json.loads(ids_file.read_text(encoding="utf-8"))

    l0 = np.full(len(user_ids), -1, dtype=np.int64)
    for i, asin in enumerate(user_ids):
        entry = cb.get(asin)
        if entry:
            l0[i] = int(entry[0])
    return l0, str(cb_path)


# ------------------------------------------------------------- re-cluster

def balanced_recluster(points: np.ndarray, K: int, n_iters: int, tau: float,
                       capacity_ratio: float, seed: int, device) -> np.ndarray:
    """KMeans centroids + Sinkhorn capacity-constrained assignment.

    ``points`` is whatever space we cluster in: [n, D] high-dim residuals or
    [n, 2] t-SNE coordinates.  Returns labels [n] (never over cap).
    """
    km = KMeans(n_clusters=K, n_init=10, random_state=seed)
    km.fit(points)
    centroids = km.cluster_centers_                     # [K, D]

    # squared euclidean distance matrix [n, K] (same metric as training)
    P_t = torch.from_numpy(points.astype(np.float32)).to(device)
    C_t = torch.from_numpy(centroids).float().to(device)
    d = torch.cdist(P_t, C_t, p=2).pow(2)               # [n, K]

    labels = sinkhorn_assign(
        d, n_iters=n_iters, tau=tau, capacity_ratio=capacity_ratio)
    return labels.cpu().numpy()


def knn_purity(points: np.ndarray, y: np.ndarray, k: int = 10) -> float:
    if len(np.unique(y)) < 2:
        return 0.0
    nn = NearestNeighbors(n_neighbors=k + 1).fit(points)
    _, ind = nn.kneighbors(points)
    return float((y[ind[:, 1:]] == y[:, None]).mean())


# ------------------------------------------------------------------- main

def main():
    parser = argparse.ArgumentParser(
        description="Per-crowd balanced re-clustering + t-SNE for all 32 crowds."
    )
    parser.add_argument("--category", type=str, default="Beauty")
    parser.add_argument("--cache-dir", type=str, default="cache")
    parser.add_argument("--codebook-name", type=str,
                        default="codebook-user-sinkhorn.json")
    parser.add_argument("--space", type=str, default="residual",
                        choices=["residual", "latent"])
    parser.add_argument("--residual-layer", type=int, default=1,
                        help="Which layer's residual to use (1 = z_e - q_0).")
    parser.add_argument("--vec-dim", type=int, default=512)
    parser.add_argument("--latent-dim", type=int, default=256)
    parser.add_argument("--latent-dir", type=str, default=None)
    parser.add_argument("--K", type=int, default=64,
                        help="Number of re-clusters per crowd (try 8/16/32/64).")
    parser.add_argument("--sinkhorn-iters", type=int, default=10)
    parser.add_argument("--tau", type=float, default=0.1)
    parser.add_argument("--capacity-ratio", type=float, default=1.2)
    parser.add_argument("--per-class", type=int, default=0,
                        help="Cap users per crowd before t-SNE (0 = keep all).")
    parser.add_argument("--min-panel-points", type=int, default=30)
    parser.add_argument("--method", type=str, default="tsne", choices=["tsne", "umap"])
    parser.add_argument("--use-umap", type=int, default=0, choices=[0, 1])
    parser.add_argument("--perplexity", type=float, default=30.0)
    parser.add_argument("--n-iter", type=int, default=1000)
    parser.add_argument("--cluster-in", type=str, default="highdim",
                        choices=["highdim", "2d"],
                        help="'highdim' = cluster the D-dim vectors (structural "
                             "probe); '2d' = cluster the t-SNE coordinates "
                             "(visual partition only, labels carry no model "
                             "meaning).")
    parser.add_argument("--draw-regions", type=int, default=0,
                        help="With --cluster-in 2d: draw translucent region "
                            "backgrounds instead of plain points.")
    parser.add_argument("--point-size", type=float, default=30.0)
    parser.add_argument("--alpha", type=float, default=0.85)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--output", type=str, default=None)
    args = parser.parse_args()

    method = "umap" if args.use_umap else args.method
    device = torch.device(args.device) if args.device else torch.device(
        "cuda:0" if torch.cuda.is_available() else "cpu")
    rng = np.random.default_rng(args.seed)

    X, x_src = load_residuals(args)
    l0, cb_src = load_layer0(args)
    if X.shape[0] != l0.shape[0]:
        raise SystemExit(
            f"[ERROR] row mismatch: vectors {X.shape[0]} vs ids {l0.shape[0]}")

    # rows without a layer-0 code or with a zero vector are unusable
    keep = (l0 >= 0) & (np.abs(X).sum(axis=1) > 0)
    X, l0 = X[keep], l0[keep]
    print(f"[DATA] vectors {X.shape} <- {x_src}")
    print(f"[DATA] codebook  <- {cb_src}")
    print(f"[FILTER] kept {X.shape[0]} users with layer-0 code and non-zero vector")

    crowds = sorted(set(int(c) for c in np.unique(l0)))
    sizes = {c: int((l0 == c).sum()) for c in crowds}
    crowds = [c for c in crowds if sizes[c] >= args.min_panel_points]
    print(f"[ZOOM ] {len(crowds)} crowds, sizes min/median/max = "
          f"{min(sizes[c] for c in crowds)}/{int(np.median([sizes[c] for c in crowds]))}"
          f"/{max(sizes[c] for c in crowds)}")
    cap = int(np.ceil(args.capacity_ratio * min(sizes[c] for c in crowds) / args.K))
    print(f"[CONF ] recluster K={args.K}  cap≈{cap}  iters={args.sinkhorn_iters}  "
          f"tau={args.tau}  metric=squared-euclidean (matches training)  "
          f"cluster-in={args.cluster-in if False else args.cluster_in}")

    n = len(crowds)
    n_row = n_col = int(np.ceil(np.sqrt(n)))
    fig, axes = plt.subplots(n_row, n_col,
                             figsize=(5.2 * n_col, 5.0 * n_row), dpi=150)
    axes = np.atleast_1d(axes).ravel()
    for ax_extra in axes[n:]:
        ax_extra.set_visible(False)

    palette = zoom_palette()
    n_marker = len(ZOOM_MARKERS)
    report = {}
    suffix = f"{args.space}{args.residual_layer}_K{args.K}_{args.cluster_in}_{args.category}"
    out_prefix = f"recluster_zoom_{suffix}"

    for ax, sid in zip(axes, crowds):
        sub = np.where(l0 == sid)[0]
        sub = subsample_per_class(sub, l0, args.per_class, rng)
        R = np.asarray(X[sub], dtype=np.float32)
        n_pts = R.shape[0]

        Z, proj_desc = reduce_2d(R, method, args.perplexity, args.n_iter, args.seed)

        # cluster in the requested space (2D or high-dim)
        cluster_pts = Z.astype(np.float32) if args.cluster_in == "2d" else R
        labels = balanced_recluster(
            cluster_pts, args.K, args.sinkhorn_iters, args.tau,
            args.capacity_ratio, args.seed, device)
        counts = np.bincount(labels, minlength=args.K)
        purity = knn_purity(cluster_pts, labels)

        print(f"[PANEL] layer0={sid:<3d} n={n_pts:<5d} "
              f"clusters_used={int((counts > 0).sum())}/{args.K} "
              f"size min/med/max={counts.min()}/{int(np.median(counts))}/{counts.max()} "
              f"purity({args.cluster_in})={purity:.3f}  {proj_desc}")

        if args.cluster_in == "2d" and args.draw_regions:
            # translucent Voronoi-style background per cluster (visual partition)
            from scipy.spatial import cKDTree
            xx, yy = np.meshgrid(
                np.linspace(Z[:, 0].min() - 5, Z[:, 0].max() + 5, 300),
                np.linspace(Z[:, 1].min() - 5, Z[:, 1].max() + 5, 300))
            grid = np.column_stack([xx.ravel(), yy.ravel()])
            _, nearest = cKDTree(Z).query(grid, k=1)
            grid_labels = labels[nearest].reshape(xx.shape)
            for code in np.unique(labels):
                mask = grid_labels == code
                if not mask.any():
                    continue
                ax.contourf(xx, yy, np.where(mask, code, np.nan),
                            levels=[code - 0.5, code + 0.5],
                            colors=[palette[code % len(palette)]],
                            alpha=0.12)

        for code in np.unique(labels):
            m = labels == code
            ax.scatter(Z[m, 0], Z[m, 1], s=args.point_size, alpha=args.alpha,
                       linewidths=0,
                       color=palette[code % len(palette)],
                       marker=ZOOM_MARKERS[(code // len(palette)) % n_marker],
                       rasterized=n_pts > 3000)
        ax.text(0.02, 0.98, f"layer0 = {sid}", transform=ax.transAxes,
                ha="left", va="top", fontsize=10,
                bbox=dict(facecolor="white", alpha=0.8, edgecolor="none"))
        ax.set_xticks([]), ax.set_yticks([])
        ax.grid(True, linestyle="--", linewidth=0.4, alpha=0.4)

        report[str(sid)] = {
            "n": int(n_pts),
            "clusters_used": int((counts > 0).sum()),
            "cluster_size_min": int(counts.min()),
            "cluster_size_median": int(np.median(counts)),
            "cluster_size_max": int(counts.max()),
            "knn_purity_in_cluster_space": round(purity, 4),
        }
        np.savez(f"debug_embeddings/{out_prefix}_sid{sid}_coords.npz",
                 z=Z, code=labels, user_row=sub)

    fig.tight_layout()
    out = args.output or f"debug_embeddings/{out_prefix}.png"
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"[SAVE] figure -> {out}")

    report_path = Path(out).with_suffix(".json")
    report_path.write_text(json.dumps({
        "config": {
            "category": args.category, "space": args.space,
            "residual_layer": args.residual_layer, "K": args.K,
            "cluster_in": args.cluster_in,
            "sinkhorn_iters": args.sinkhorn_iters, "tau": args.tau,
            "capacity_ratio": args.capacity_ratio, "seed": args.seed,
            "vectors": x_src, "codebook": cb_src,
            "note": ("labels are per-crowd RE-CLUSTERING (not model SID); "
                     if True else "") + (
                        "clustered in 2D t-SNE coords -> visual partition only"
                        if args.cluster_in == "2d" else
                        "clustered in high-dim vectors -> structural probe"),
        },
        "crowds": report,
    }, indent=2), encoding="utf-8")
    print(f"[SAVE] report -> {report_path}")
    print(f"[DONE] re-clustered {len(crowds)} crowds with K={args.K}; "
          f"labels are per-crowd re-clustering, NOT model SID")


if __name__ == "__main__":
    main()
