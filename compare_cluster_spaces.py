#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Side-by-side comparison of two clustering spaces for two crowds.

Two panels, ONE figure:

    left  (--sid-2d)      : t-SNE first, then balanced K-clustering in the
                            2D plane          -> "visual partition"
    right (--sid-highdim) : balanced K-clustering in the D-dim residual space,
                            then the SAME t-SNE layout -> "structural probe"

The t-SNE coordinates are computed once per crowd and shared by both panels,
so the only difference is *where the labels come from*.  Cluster ids are
arbitrary, so by default (--align 1) the high-dim labels are permuted
(Hungarian matching on 2D cluster centroids) to line up with the 2D clusters;
otherwise identical colours would mean nothing across panels.

Style: no background regions, no title, no legend, no annotations, no ticks --
only the scatter, using the same encoding as visualize_user_tsne_zoom.py
(16 strong colours x 4 markers, colour = code % 16, marker = code // 16).

Example
-------
    python3 compare_cluster_spaces.py \
        --category Beauty \
        --codebook-name codebook-user-sinkhorn-Dec-09-2225.json \
        --latent-dir /root/autodl-tmp/SCRec_latent/Beauty-Dec-09-2225 \
        --sid-2d 8 --sid-highdim 14 --K 64
    # -> debug_embeddings/compare_2d_vs_highdim_K64_Beauty.png
"""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

from recluster_zoom_all import (
    balanced_recluster,
    knn_purity,
    load_layer0,
    load_residuals,
    zoom_palette,
    ZOOM_MARKERS,
)
from visualize_user_tsne import reduce_2d


# ------------------------------------------------------------------ helpers

def cluster_centroids_2d(Z: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Centroid of each cluster in the 2D projection (rows = cluster id)."""
    n_clusters = int(labels.max()) + 1
    out = np.full((n_clusters, 2), np.nan, dtype=np.float32)
    for c in range(n_clusters):
        m = labels == c
        if m.any():
            out[c] = Z[m].mean(axis=0)
    return out


def align_labels(labels: np.ndarray, Z: np.ndarray,
                 ref_labels: np.ndarray) -> np.ndarray:
    """Permute `labels` so its 2D centroids best match `ref_labels` centroids.

    Uses Hungarian matching on centroid distances; unmatched clusters keep
    their own id.  This only renames clusters -- the partition is unchanged.
    """
    src = cluster_centroids_2d(Z, labels)
    ref = cluster_centroids_2d(Z, ref_labels)

    valid_src = ~np.isnan(src).any(axis=1)
    valid_ref = ~np.isnan(ref).any(axis=1)
    s_idx = np.flatnonzero(valid_src)
    r_idx = np.flatnonzero(valid_ref)
    if s_idx.size == 0 or r_idx.size == 0:
        return labels

    cost = np.linalg.norm(src[s_idx][:, None, :] - ref[r_idx][None, :, :], axis=-1)
    row, col = linear_sum_assignment(cost)

    mapping = np.arange(len(src))
    mapping[s_idx[row]] = r_idx[col]
    return mapping[labels]


def plot_panel(ax, Z, labels, palette, point_size, alpha, rasterized, method="tsne"):
    n_marker = len(ZOOM_MARKERS)
    for code in np.unique(labels):
        m = labels == code
        ax.scatter(
            Z[m, 0], Z[m, 1],
            s=point_size, alpha=alpha, linewidths=0,
            color=palette[code % len(palette)],
            marker=ZOOM_MARKERS[(code // len(palette)) % n_marker],
            rasterized=rasterized,
        )
    # same furniture as the global SID figure (visualize_user_tsne.py)
    ax.set_xlabel(f"{method.upper()} 1", fontsize=14)
    ax.set_ylabel(f"{method.upper()} 2", fontsize=14)
    ax.grid(True, linestyle="--", linewidth=0.4, alpha=0.4)


# -------------------------------------------------------------------- main

def main():
    parser = argparse.ArgumentParser(
        description="Left: 2D clustering. Right: high-dim clustering on the same t-SNE.")
    parser.add_argument("--category", type=str, default="Beauty")
    parser.add_argument("--cache-dir", type=str, default="cache")
    parser.add_argument("--codebook-name", type=str,
                        default="codebook-user-sinkhorn.json")
    parser.add_argument("--space", type=str, default="residual",
                        choices=["residual", "latent"])
    parser.add_argument("--residual-layer", type=int, default=1)
    parser.add_argument("--vec-dim", type=int, default=512)
    parser.add_argument("--latent-dim", type=int, default=256)
    parser.add_argument("--latent-dir", type=str, default=None)
    parser.add_argument("--sid-2d", type=int, default=8,
                        help="layer-0 crowd used in the LEFT panel (2D clustering).")
    parser.add_argument("--sid-highdim", type=int, default=14,
                        help="layer-0 crowd used in the RIGHT panel (high-dim clustering).")
    parser.add_argument("--K", type=int, default=64)
    parser.add_argument("--sinkhorn-iters", type=int, default=10)
    parser.add_argument("--tau", type=float, default=0.1)
    parser.add_argument("--capacity-ratio", type=float, default=1.2)
    parser.add_argument("--method", type=str, default="tsne", choices=["tsne", "umap"])
    parser.add_argument("--use-umap", type=int, default=0, choices=[0, 1])
    parser.add_argument("--perplexity", type=float, default=30.0)
    parser.add_argument("--n-iter", type=int, default=1000)
    parser.add_argument("--point-size", type=float, default=30.0)
    parser.add_argument("--alpha", type=float, default=0.85)
    parser.add_argument("--align", type=int, default=1,
                        help="1 = permute high-dim cluster ids to match the 2D ones "
                             "(Hungarian on 2D centroids) so colours are comparable.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--figsize", type=str, default="6.5,5.2",
                        help="Per-panel size in inches, 'w,h'.")
    parser.add_argument("--output", type=str, default=None)
    args = parser.parse_args()

    method = "umap" if args.use_umap else args.method
    device = torch.device(args.device) if args.device else torch.device(
        "cuda:0" if torch.cuda.is_available() else "cpu")

    X, x_src = load_residuals(args)
    l0, cb_src = load_layer0(args)
    if X.shape[0] != l0.shape[0]:
        raise SystemExit(
            f"[ERROR] row mismatch: vectors {X.shape[0]} vs ids {l0.shape[0]}")
    keep = (l0 >= 0) & (np.abs(X).sum(axis=1) > 0)
    X, l0 = X[keep], l0[keep]
    print(f"[DATA] vectors {X.shape} <- {x_src}")
    print(f"[DATA] codebook <- {cb_src}")

    palette = zoom_palette()
    w, h = (float(v) for v in args.figsize.split(","))
    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(2 * w, h), dpi=150)

    panels = [
        (ax_l, args.sid_2d, "2d"),
        (ax_r, args.sid_highdim, "highdim"),
    ]
    ref_labels_2d = None

    for ax, sid, mode in panels:
        sub = np.where(l0 == sid)[0]
        R = np.asarray(X[sub], dtype=np.float32)
        if R.shape[0] < 10:
            raise SystemExit(f"[ERROR] crowd {sid} has only {R.shape[0]} users")

        # ONE projection per crowd, shared by both clustering spaces
        Z, proj_desc = reduce_2d(R, method, args.perplexity, args.n_iter, args.seed)

        cluster_pts = Z.astype(np.float32) if mode == "2d" else R
        labels = balanced_recluster(
            cluster_pts, args.K, args.sinkhorn_iters, args.tau,
            args.capacity_ratio, args.seed, device)

        if mode == "2d":
            ref_labels_2d = labels
        elif args.align and ref_labels_2d is not None:
            labels = align_labels(labels, Z, ref_labels_2d)
            print("[ALIGN] high-dim cluster ids permuted to match the 2D partition")

        purity = knn_purity(cluster_pts, labels)
        counts = np.bincount(labels, minlength=args.K)
        print(f"[PANEL] layer0={sid:<3d} mode={mode:<7s} n={R.shape[0]:<5d} "
              f"clusters_used={int((counts > 0).sum())}/{args.K} "
              f"purity({mode})={purity:.3f}  {proj_desc}")

        plot_panel(ax, Z, labels, palette, args.point_size, args.alpha,
                   rasterized=R.shape[0] > 3000, method=method)

    fig.tight_layout()
    out = args.output or (
        f"debug_embeddings/compare_2d_vs_highdim_K{args.K}_{args.category}.png")
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"[SAVE] figure -> {out}")
    print(f"[DONE] left=layer0 {args.sid_2d} (2D clustering) | "
          f"right=layer0 {args.sid_highdim} (high-dim clustering, same t-SNE) | "
          f"K={args.K}, align={bool(args.align)}")


if __name__ == "__main__":
    main()
