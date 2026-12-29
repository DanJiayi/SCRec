#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Perturb one layer of a user-SID codebook by random pairwise swaps.

Reads ``{user_id: [c0, c1, ..., cL-1]}`` (e.g. ``codebook-user-balanced.json``),
randomly swaps the chosen layer's code between ``n_pairs = round(frac * N / 2)``
pairs of users, and writes a new codebook JSON.  All other layers are kept
untouched, and because the perturbation is a permutation of labels the per-code
counts (class sizes) are preserved exactly.

The output JSON can be passed directly to ``visualize_user_tsne.py``:

    python3 perturb_codebook.py --frac 0.1 --seed 0
    python3 visualize_user_tsne.py --space latent --category Beauty --layer 0 \\
        --latent-dir /root/autodl-tmp/SCRec_latent/latent_balanced \\
        --codebook-name codebook-user-balanced-p0.1.json --per-class 400 \\
        --output debug_embeddings/tsne_user_balanced_p0.1_Beauty.png
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(
        description='Randomly swap one layer of user SIDs in a codebook JSON.')
    parser.add_argument(
        '--src', type=str,
        default='cache/AmazonReviews2014/Beauty/codebook/codebook-user-balanced.json',
        help='Source codebook JSON.')
    parser.add_argument(
        '--dst', type=str, default=None,
        help='Destination JSON. Default: <src-stem>-p<frac>.json (plus -l<layer> '
             'when layer != 0) next to the source file.')
    parser.add_argument(
        '--frac', type=float, default=0.1,
        help='Perturbation magnitude in [0, 1]: fraction of users whose chosen '
             'layer code is involved in a swap (n_pairs = round(frac * N / 2)).')
    parser.add_argument(
        '--layer', type=int, default=0,
        help='Which SID digit to perturb (0 = first-level codebook).')
    parser.add_argument('--seed', type=int, default=0,
                        help='Random seed for the swaps.')
    args = parser.parse_args()

    if not (0.0 <= args.frac <= 1.0):
        raise SystemExit(f'[ERROR] --frac must be in [0, 1], got {args.frac}')

    src = Path(args.src)
    if not src.exists():
        raise SystemExit(f'[ERROR] source codebook not found: {src}')

    with open(src, 'r', encoding='utf-8') as f:
        cb = json.load(f)

    # Keys whose entry has the requested layer.
    keys = [k for k, v in cb.items()
            if isinstance(v, list) and len(v) > args.layer]
    n = len(keys)
    if n < 2:
        raise SystemExit(f'[ERROR] fewer than 2 usable users in {src}')

    codes = np.asarray([int(cb[k][args.layer]) for k in keys], dtype=np.int64)
    orig = codes.copy()

    n_pairs = int(round(args.frac * n / 2.0))
    n_pairs = max(0, min(n_pairs, n // 2))
    rng = np.random.default_rng(args.seed)
    order = rng.permutation(n)
    for t in range(n_pairs):
        i, j = int(order[2 * t]), int(order[2 * t + 1])
        codes[i], codes[j] = codes[j], codes[i]

    # Pairwise swaps must preserve the global multiset of codes.
    assert np.array_equal(np.sort(codes), np.sort(orig)), \
        'internal error: swap changed the code multiset'

    changed = int((codes != orig).sum())

    # Write the new JSON (only the perturbed layer is modified).
    out = {}
    for k, v in cb.items():
        out[k] = list(v)
    for k, c in zip(keys, codes):
        out[k][args.layer] = int(c)

    if args.dst:
        dst = Path(args.dst)
    else:
        tag = f'p{args.frac:g}'
        if args.layer != 0:
            tag = f'l{args.layer}{tag}'
        dst = src.with_name(f'{src.stem}-{tag}.json')

    dst.parent.mkdir(parents=True, exist_ok=True)
    with open(dst, 'w', encoding='utf-8') as f:
        json.dump(out, f)

    n_codes = int(codes.max()) + 1 if n else 0
    counts = np.bincount(codes, minlength=n_codes) if n else np.array([0])
    print(f'[PERTURB] layer={args.layer}  frac={args.frac:g}  seed={args.seed}  '
          f'users={n}')
    print(f'[PERTURB] pairs_swapped={n_pairs}  '
          f'changed_users={changed}/{n} ({changed / n:.2%})')
    print(f'[PERTURB] codes={n_codes}  per-code min/max='
          f'{int(counts.min())}/{int(counts.max())} (multiset preserved)')
    print(f'[SAVE]    {dst}')


if __name__ == '__main__':
    main()
