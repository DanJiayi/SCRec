#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""2x2 zoom panels: t-SNE of single layer-0 crowds, colored by layer-1 SID.

For K randomly chosen layer-0 codes (32-way crowd key), fit a separate
t-SNE on only the samples of that crowd and color each point by its
layer-1 code (64-way).  This answers: *inside* one crowd, does the second
SQ-VAE layer carve sub-structure?

The t-SNE is re-fit per panel (not a global projection recolored), so axes
are NOT comparable across panels -- each panel is that crowd's own geometry.

Data sources / row alignment: identical to visualize_user_tsne.py
(--space raw reads id_mapping-aligned user_pca_embeddings; --space latent
reads dump_user_latent.py output whose rows are codebook keys).

Example
-------
    # zoom panels on the residual that layer-1 Sinkhorn actually consumed
    python3 visualize_user_tsne_zoom.py --space residual --residual-layer 1 \
        --category Beauty \
        --codebook-name codebook-user-sinkhorn-Dec-09-2225.json \
        --latent-dir /root/autodl-tmp/SCRec_latent/Beauty-Dec-09-2225 \
        --k 4 --seed 42 --per-class 400
    # -> debug_embeddings/tsne_user_residual_zoom_layer0_Beauty.png (+ _coords.npz)
"""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from visualize_user_tsne import (
    _default_latent_dir,
    discrete_colors,
    load_layer_codes,
    load_latent_matrix,
    load_user_matrix,
    reduce_2d,
    subsample_per_class,
)


# ------------------------------------------------------- layer-1 code encoding
# 64 codes are encoded as 16 colors x 4 marker shapes, so every (color, shape)
# pair is unique and much easier to tell apart than 64 hues alone:
#     color  = code % 16
#     marker = code // 16      (o circle / ^ triangle / s square / D diamond)
ZOOM_MARKERS = ["o", "^", "s", "D"]


def zoom_palette(n_colors: int = 16) -> np.ndarray:
    """Strong (non-pastel) colors only: the dark half of tab20 + tab20b."""
    pool = np.vstack([
        plt.get_cmap("tab20")(np.linspace(0, 1, 20))[0::2],    # 10 strong
        plt.get_cmap("tab20b")(np.linspace(0, 1, 20))[0::2],   # 10 strong
    ])
    return pool[:n_colors]


# ------------------------------------------------------------------------ io

def load_two_layers(args):
    """Return (X_full, codes_l0, codes_l1, src) with -1 = missing."""
    if args.space in ("latent", "residual"):
        X, user_ids, src = load_latent_matrix(
            args.category, args.latent_dir, args.latent_dim)
        if args.space == "residual":
            # replace z_e with the residual that layer-`--residual-layer`
            # Sinkhorn assignment actually consumed
            base = Path(args.latent_dir) if args.latent_dir else _default_latent_dir(args.category)
            r_path = base / (f"user_residual_before_layer{args.residual_layer}"
                             f"_{args.latent_dim}d.npy")
            if not r_path.exists():
                raise SystemExit(
                    f"[ERROR] residual file not found: {r_path}\n"
                    f"        run: python3 dump_user_latent.py --category {args.category} "
                    f"(it writes r1..r{args.residual_layer} automatically)")
            X = np.load(str(r_path))
            src = str(r_path)
        base = Path(args.cache_dir) / "AmazonReviews2014" / args.category
        cb_path = base / "codebook" / args.codebook_name
        if not cb_path.exists():
            raise SystemExit(f"[ERROR] codebook not found: {cb_path}")
        cb = json.loads(cb_path.read_text(encoding="utf-8"))

        l0 = np.full(len(user_ids), -1, dtype=np.int64)
        l1 = np.full(len(user_ids), -1, dtype=np.int64)
        for i, asin in enumerate(user_ids):
            entry = cb.get(asin)
            if entry is None or len(entry) < 2:
                continue
            l0[i] = int(entry[0])
            l1[i] = int(entry[1])

        # drop rows without full SID or with an all-zero vector
        keep = (l0 >= 0) & (l1 >= 0) & (np.abs(X).sum(axis=1) > 0)
        X, l0, l1 = X[keep], l0[keep], l1[keep]
        print(f"[DATA] vectors ({args.space}, before-layer-{args.residual_layer}) "
              f"{X.shape} <- {src}")
        print(f"[DATA] codebook <- {cb_path}")
        return X, l0, l1, src

    # raw space: id_mapping-aligned rows (row 0 = [PAD])
    X, src = load_user_matrix(args.category, args.cache_dir, args.vec_dim)
    c0, cb_src, m0, b0 = load_layer_codes(
        args.category, args.cache_dir, args.codebook_name, 0)
    c1, _, m1, b1 = load_layer_codes(
        args.category, args.cache_dir, args.codebook_name, 1)
    if X.shape[0] != c0.shape[0]:
        raise SystemExit(
            f"[ERROR] row mismatch: vectors {X.shape[0]} vs id2user {c0.shape[0]}")
    uid = np.arange(X.shape[0])
    keep = (uid > 0) & (c0 >= 0) & (c1 >= 0) & (np.abs(X).sum(axis=1) > 0)
    X, c0, c1 = X[keep], c0[keep], c1[keep]
    print(f"[DATA] raw vectors {X.shape} <- {src}")
    print(f"[DATA] codebook <- {cb_src} (missing l0={m0}, l1={m1})")
    return X, c0, c1, src


# ---------------------------------------------------------------------- main

def main():
    parser = argparse.ArgumentParser(
        description="2x2 panels: per-crowd t-SNE colored by layer-1 SID."
    )
    parser.add_argument("--category", type=str, default="Beauty")
    parser.add_argument("--cache-dir", type=str, default="cache")
    parser.add_argument("--codebook-name", type=str,
                        default="codebook-user-sinkhorn.json")
    parser.add_argument("--space", type=str, default="residual",
                        choices=["raw", "latent", "residual"],
                        help="'latent' = z_e (layer-0 assignment input); "
                             "'residual' = r_d (layer-d assignment input, see "
                             "--residual-layer); 'raw' = 512-d text vectors.")
    parser.add_argument("--residual-layer", type=int, default=1,
                        help="With --space residual: which layer's assignment "
                             "input to plot (1 = z_e - q_0).")
    parser.add_argument("--vec-dim", type=int, default=512)
    parser.add_argument("--latent-dim", type=int, default=256)
    parser.add_argument("--latent-dir", type=str, default=None)
    parser.add_argument("--k", type=int, default=4, help="How many crowds to show.")
    parser.add_argument("--sids", type=str, default=None,
                        help="Comma-separated explicit crowd ids (e.g. '3,11,17,28'). "
                             "Overrides --k/--seed. Pass 'all' for every crowd.")
    parser.add_argument("--seed", type=int, default=42,
                        help="Seed for the random crowd selection.")
    parser.add_argument("--method", type=str, default="tsne", choices=["tsne", "umap"])
    parser.add_argument("--use-umap", type=int, default=0, choices=[0, 1],
                        help="1 = UMAP panels instead of t-SNE.")
    parser.add_argument("--perplexity", type=float, default=30.0)
    parser.add_argument("--n-iter", type=int, default=1000)
    parser.add_argument("--per-class", type=int, default=0,
                        help="Cap users per crowd before t-SNE (0 = keep all).")
    parser.add_argument("--min-panel-points", type=int, default=30,
                        help="Skip crowds smaller than this when sampling.")
    parser.add_argument("--layer1-size", type=int, default=64)
    parser.add_argument("--point-size", type=float, default=30.0,
                        help="Marker size in pt^2; keep >= 25 so shapes stay legible.")
    parser.add_argument("--alpha", type=float, default=0.85)
    parser.add_argument("--panel-label", type=int, default=1,
                        help="1 = draw a small 'layer0 = s' tag inside each panel.")
    parser.add_argument("--output", type=str, default=None)
    args = parser.parse_args()

    method = "umap" if args.use_umap else args.method
    rng = np.random.default_rng(args.seed)

    X, l0, l1, src = load_two_layers(args)
    n_users = X.shape[0]
    print(f"[FILTER] kept {n_users} users with both SID digits and non-zero vectors")

    # ---- pick crowds: explicit --sids, 'all', or random --k ----
    present = np.unique(l0)
    sizes = {int(c): int((l0 == c).sum()) for c in present}
    eligible = [c for c in present if sizes[int(c)] >= args.min_panel_points]
    if args.sids:
        if args.sids.strip().lower() == "all":
            chosen = sorted(eligible)
        else:
            chosen = sorted({int(s) for s in args.sids.split(",") if s.strip()})
            missing = [c for c in chosen if c not in eligible]
            if missing:
                raise SystemExit(
                    f"[ERROR] crowds {missing} not eligible "
                    f"(< {args.min_panel_points} users or absent)")
    else:
        if len(eligible) < args.k:
            raise SystemExit(
                f"[ERROR] only {len(eligible)} crowds have >= {args.min_panel_points} "
                f"users; lower --per-class/--min-panel-points")
        chosen = sorted(rng.choice(np.array(eligible), size=args.k, replace=False).tolist())
    print(f"[ZOOM ] crowds = {chosen} "
          f"(sizes: {[sizes[c] for c in chosen]})")

    # ---- one panel per crowd ----
    k = len(chosen)
    n_row = n_col = int(np.ceil(np.sqrt(k))) if k > 1 else 1
    if k == 2:
        n_row, n_col = 1, 2
    elif k == 4:
        n_row, n_col = 2, 2
    fig, axes = plt.subplots(n_row, n_col, figsize=(6.5 * n_col, 6.0 * n_row), dpi=150)
    axes = np.atleast_1d(axes).ravel()[:k]
    for ax_extra in axes[k:]:
        ax_extra.set_visible(False)

    palette = zoom_palette()                     # 16 strong colors
    n_marker = len(ZOOM_MARKERS)

    npz_payload = {}
    for ax, sid in zip(axes, chosen):
        sub = np.where(l0 == sid)[0]
        sub = subsample_per_class(sub, l0, args.per_class, rng)
        Xs = np.asarray(X[sub], dtype=np.float32)
        ys = l1[sub]
        n_l1 = len(np.unique(ys))

        Z, proj_desc = reduce_2d(Xs, method, args.perplexity, args.n_iter, args.seed)
        print(f"[PANEL] layer0={sid:<3d} n={ys.size:<5d} distinct layer1={n_l1:<3d} {proj_desc}")

        for code in np.unique(ys):
            m = ys == code
            ax.scatter(
                Z[m, 0], Z[m, 1],
                s=args.point_size,
                alpha=args.alpha,
                linewidths=0,
                color=palette[code % len(palette)],          # 16 colors
                marker=ZOOM_MARKERS[(code // len(palette)) % n_marker],  # 4 shapes
                rasterized=ys.size > 3000,
            )
        if args.panel_label:
            ax.text(0.02, 0.98, f"layer0 = {sid}", transform=ax.transAxes,
                    ha="left", va="top", fontsize=11,
                    bbox=dict(facecolor="white", alpha=0.8, edgecolor="none"))
        ax.set_xlabel(f"{method.upper()} 1", fontsize=10)
        ax.set_ylabel(f"{method.upper()} 2", fontsize=10)
        ax.grid(True, linestyle="--", linewidth=0.4, alpha=0.4)
        ax.tick_params(labelsize=8)
        npz_payload[f"z{sid}"], npz_payload[f"code{sid}"] = Z, ys

    fig.tight_layout()
    out = args.output or (
        f"debug_embeddings/{method}_user_{args.space}_zoom_layer0_{args.category}.png")
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"[SAVE] figure -> {out}")

    npz_payload["sids"] = np.array(chosen)
    np.savez(out.rsplit(".", 1)[0] + "_coords.npz", **npz_payload)
    print(f"[SAVE] coords -> {out.rsplit('.', 1)[0]}_coords.npz")
    print(f"[DONE] {src} | crowds={chosen} | "
          f"layer1 code -> color=code%{len(palette)}, marker=code//{len(palette)} "
          f"({args.layer1_size}-way)")


if __name__ == "__main__":
    main()
