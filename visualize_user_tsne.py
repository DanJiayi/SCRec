#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""t-SNE (or UMAP) projection of user vectors, colored by a user-SID layer.

Data sources
------------
--space raw (default)
    cache/AmazonReviews2014/{category}/processed/
        user_pca_embeddings_{d}d.npy   (preferred, row 0 = zero [PAD] row)
        user_embeddings.sent_emb + user_embeddings_meta.json  (fallback)
        id_mapping.json                (id2user, index 0 = '[PAD]')

--space latent
    <latent-dir>/user_latent_z{d}d.npy           float32  [N, latent_dim=256]
    <latent-dir>/user_latent_z{d}d_user_ids.json list[str] aligned with .npy
    (produced by dump_user_latent.py)
    codebook-user-sinkhorn.json is still read for SID labels.

Row alignment: row `i` of the vector matrix == user id `i` == `id2user[i]`.
The first SID digit (`--layer 0`) is the 32-way crowd key used by MLoRA.

Example
-------
    # raw 512-d text vectors (default)
    python3 visualize_user_tsne.py --category Sports_and_Outdoors --layer 0 --per-class 400

    # Sinkhorn latent space (256-d z_e)
    python3 visualize_user_tsne.py --space latent --category Sports_and_Outdoors --layer 0 --per-class 400

    # UMAP on latent space
    python3 visualize_user_tsne.py --space latent --use-umap 1 --category Sports_and_Outdoors --layer 0
"""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")          # headless servers: always render to file
import matplotlib.pyplot as plt
import numpy as np


# --------------------------------------------------------------------------- io

def _default_latent_dir(category: str) -> Path:
    """Prefer data disk when available, fall back to cache/."""
    autodl = Path("/root/autodl-tmp/SCRec_latent")
    if autodl.parent.exists():
        return autodl
    return Path("cache") / "AmazonReviews2014" / category / "processed"


def load_latent_matrix(category: str, latent_dir: str | None, latent_dim: int):
    """Load z_e produced by dump_user_latent.py.

    Returns (matrix [N, D], user_ids list[str], source description).
    Row i == user_ids[i] == a key in codebook-user-sinkhorn.json.
    """
    base = Path(latent_dir) if latent_dir else _default_latent_dir(category)
    npy = base / f"user_latent_z{latent_dim}d.npy"
    ids_path = base / f"user_latent_z{latent_dim}d_user_ids.json"

    # fall back to any user_latent_z*d.npy in the same directory
    if not npy.exists():
        cands = sorted(base.glob("user_latent_z*d.npy"))
        if cands:
            npy = cands[0]
            dim_str = npy.stem.replace("user_latent_z", "").replace("d", "")
            ids_path = base / f"user_latent_z{dim_str}d_user_ids.json"

    if not npy.exists():
        raise SystemExit(
            f"[ERROR] latent file not found in {base}\n"
            f"        run: python3 dump_user_latent.py --category {category}"
        )
    if not ids_path.exists():
        raise SystemExit(
            f"[ERROR] user-id file not found: {ids_path}\n"
            f"        run: python3 dump_user_latent.py --category {category}"
        )

    matrix = np.load(str(npy))
    user_ids = json.loads(ids_path.read_text(encoding="utf-8"))
    return matrix, user_ids, str(npy)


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
    # --space controls which vector space to project
    parser.add_argument("--space", type=str, default="raw", choices=["raw", "latent"],
                        help="'raw' = user_pca_embeddings (512d text vectors, default); "
                             "'latent' = z_e from dump_user_latent.py (256d RQ-VAE encoder).")
    parser.add_argument("--vec-dim", type=int, default=512,
                        help="For --space raw: prefer user_pca_embeddings_{d}d.npy")
    parser.add_argument("--latent-dim", type=int, default=256,
                        help="For --space latent: prefer user_latent_z{d}d.npy")
    parser.add_argument("--latent-dir", type=str, default=None,
                        help="For --space latent: directory with the .npy+.json from "
                             "dump_user_latent.py. Auto-detected if omitted.")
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
    parser.add_argument("--legend", action="store_true",
                        help="Draw the 32-entry legend (default: off for a cleaner plot).")
    parser.add_argument("--output", type=str, default=None,
                        help="Default: debug_embeddings/{method}_user_sid{layer}_{category}.png")
    args = parser.parse_args()

    # --use-umap 1/0 is the primary switch; --method stays as an explicit fallback
    method = "umap" if args.use_umap else args.method
    rng = np.random.default_rng(42)

    # ---- load vectors depending on --space ----
    if args.space == "latent":
        X_full, latent_user_ids, vec_src = load_latent_matrix(
            args.category, args.latent_dir, args.latent_dim)
        # For latent space the row order is already aligned to codebook keys;
        # we build a code array indexed by position in latent_user_ids rather
        # than by id_mapping row number so we avoid any id_mapping dependency.
        cb_path = (Path(args.cache_dir) / "AmazonReviews2014" / args.category
                   / "codebook" / args.codebook_name)
        if not cb_path.exists():
            raise SystemExit(
                f"[ERROR] user SID codebook not found: {cb_path}\n"
                f"        run: python3 train_rqvae_user_sid_sinkhorn.py --category {args.category}"
            )
        codebook = json.loads(cb_path.read_text(encoding="utf-8"))
        # Build codes aligned with latent_user_ids
        raw_codes_latent = np.full(len(latent_user_ids), -1, dtype=np.int64)
        n_missing = n_bad = 0
        for i, asin in enumerate(latent_user_ids):
            entry = codebook.get(asin)
            if entry is None:
                n_missing += 1
                continue
            if len(entry) <= args.layer:
                n_bad += 1
                continue
            raw_codes_latent[i] = int(entry[args.layer])
        print(f"[DATA] latent vectors {X_full.shape} <- {vec_src}")
        cb_src = str(cb_path)
        print(f"[DATA] SID codebook   <- {cb_path} "
              f"(missing={n_missing}, bad_len={n_bad})")

        # filter: no SID or zero vector (zero rows were already dropped by dump_user_latent)
        keep = (raw_codes_latent >= 0) & (np.abs(X_full).sum(axis=1) > 0)
        idx_latent = np.where(keep)[0]
        print(f"[FILTER] keep {idx_latent.size}/{X_full.shape[0]} latent users")
        if idx_latent.size < 10:
            raise SystemExit("[ERROR] fewer than 10 plottable users in latent space")

        idx_latent = subsample_per_class(idx_latent, raw_codes_latent, args.per_class, rng)
        if args.max_points > 0 and idx_latent.size > args.max_points:
            idx_latent = np.sort(rng.choice(idx_latent, size=args.max_points, replace=False))

        Xs = np.asarray(X_full[idx_latent], dtype=np.float32)
        ys = raw_codes_latent[idx_latent]
        idx = idx_latent          # used only for saving coords
        codes_for_stats = raw_codes_latent
    else:
        # ---- raw 512-d text vectors (original behaviour) ----
        X_full, vec_src = load_user_matrix(args.category, args.cache_dir, args.vec_dim)
        codes, cb_src, n_missing, n_bad_len = load_layer_codes(
            args.category, args.cache_dir, args.codebook_name, args.layer)
        print(f"[DATA] user vectors {X_full.shape} <- {vec_src}")
        print(f"[DATA] SID codebook <- {cb_src} "
              f"(missing={n_missing}, bad_len={n_bad_len})")

        if X_full.shape[0] != codes.shape[0]:
            raise SystemExit(
                f"[ERROR] row count mismatch: vectors {X_full.shape[0]} vs id2user {codes.shape[0]}")

        uid = np.arange(X_full.shape[0])
        keep = (uid > 0) & (codes >= 0) & (np.abs(X_full).sum(axis=1) > 0)
        idx = uid[keep]
        print(f"[FILTER] keep {idx.size}/{X_full.shape[0]} users "
              f"(dropped {X_full.shape[0] - idx.size}: [PAD] / no SID / zero vector)")
        if idx.size < 10:
            raise SystemExit("[ERROR] fewer than 10 plottable users; nothing to visualize")

        idx = subsample_per_class(idx, codes, args.per_class, rng)
        if args.max_points > 0 and idx.size > args.max_points:
            idx = np.sort(rng.choice(idx, size=args.max_points, replace=False))

        Xs = np.asarray(X_full[idx], dtype=np.float32)
        ys = codes[idx]
        codes_for_stats = codes
    if args.normalize:
        Xs = Xs / np.maximum(np.linalg.norm(Xs, axis=1, keepdims=True), 1e-12)
        print("[PREP] L2-normalized user vectors")
        print("       NOTE: Sinkhorn uses Euclidean distance; for latent space "
              "normalize only for comparison, not as default.")

    n_codes = int(ys.max()) + 1
    counts = np.bincount(ys, minlength=n_codes)
    print(f"[SID ] layer={args.layer}  codes={n_codes}  points={ys.size}  "
          f"per-code min/max/median={counts.min()}/{counts.max()}/{int(np.median(counts))}")
    print(f"[PROJ] space={args.space}  dim={Xs.shape[1]}  method={method}")

    # ---- project ----
    print(f"[PROJ] {method} on {Xs.shape} ...")
    Z, proj_desc = reduce_2d(Xs, method, args.perplexity, args.n_iter, 42)
    print(f"[PROJ] done: {proj_desc}")

    # ---- plot ----
    colors = discrete_colors(n_codes)
    cb_tag = Path(args.codebook_name).stem.replace("codebook-user-", "")
    suffix = "" if cb_tag == "sinkhorn" else f"_{cb_tag}"
    out = args.output or (
        f"debug_embeddings/{method}_user_{args.space}_sid{args.layer}"
        f"{suffix}_{args.category}.png"
    )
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
    ax.grid(True, linestyle="--", linewidth=0.4, alpha=0.4)
    if args.legend:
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
