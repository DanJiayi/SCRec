#!/usr/bin/env python3
"""
Compute group-averaged user embeddings for the 2048-slot lattice.

Groups users by the first two digits of their Sinkhorn codebook
(32 ``d0`` values x 64 ``d1`` values = 2048 groups) and averages the PCA
embeddings of the users falling into each group.

Directory layout (same convention as ``genrec/models/CSA/tokenizer.py``)::

    cache/AmazonReviews2014/<category>/
        codebook/
            codebook-user-sinkhorn.json      <- user SID codes
        processed/
            id_mapping.json                  <- user ASIN -> row index
            user_pca_embeddings_512d.npy     <- per-user vectors

Fallback chain for groups with fewer than ``--min-count`` users:
  1. direct mean of the group               (>= min_count users)
  2. mean of all users sharing the same d0  (32 bucket level)
  3. global mean over all usable users

Usage:
    python preprocess/compute_group_embeddings.py \
        --category Beauty --pca-dim 512 --min-count 5
"""

import argparse
import json
import os
import sys
from collections import defaultdict

import numpy as np

N_D0 = 32          # first SID digit vocab (user_sid_codebook_sizes[0])
N_D1 = 64          # second SID digit vocab (user_sid_codebook_sizes[1])
N_GROUPS = N_D0 * N_D1

# Fallback level markers stored in the side-car meta (integers, not negatives,
# so "d0 fallback" and "global fallback" can never be confused).
LEVEL_DIRECT = 1
LEVEL_D0 = 2
LEVEL_GLOBAL = 3


def _resolve_paths(cache_dir, category):
    """Return (codebook_dir, processed_dir) for a category."""
    root = os.path.join(cache_dir, 'AmazonReviews2014', category)
    return os.path.join(root, 'codebook'), os.path.join(root, 'processed')


def _first_existing(candidates):
    for path in candidates:
        if path and os.path.exists(path):
            return path
    return None


def main():
    parser = argparse.ArgumentParser(
        description='Compute group-averaged user embeddings (2048 x D)')
    parser.add_argument('--category', type=str, default='Beauty',
                        help='Amazon category name')
    parser.add_argument('--cache-dir', type=str, default='cache',
                        help='Cache directory root')
    parser.add_argument('--pca-dim', type=int, default=512,
                        help='Dimension of the PCA embeddings to load')
    parser.add_argument('--min-count', type=int, default=5,
                        help='Minimum users per group before falling back')
    parser.add_argument('--codebook-name', type=str,
                        default='codebook-user-sinkhorn.json',
                        help='User codebook filename (looked up under codebook/)')
    parser.add_argument('--codebook-path', type=str, default=None,
                        help='Explicit path to the user codebook (overrides the above)')
    parser.add_argument('--processed-dir', type=str, default=None,
                        help='Explicit processed/ dir (defaults to <cache>/AmazonReviews2014/<category>/processed)')
    args = parser.parse_args()

    codebook_dir, processed_dir = _resolve_paths(args.cache_dir, args.category)
    if args.processed_dir:
        processed_dir = args.processed_dir

    # ── 1) User SID codebook: lives under codebook/, not processed/ ─────────
    codebook_path = _first_existing([
        args.codebook_path,
        os.path.join(codebook_dir, args.codebook_name),
        os.path.join(processed_dir, args.codebook_name),   # legacy layout
    ])
    if codebook_path is None:
        print('[ERROR] User SID codebook not found. Looked in:')
        if args.codebook_path:
            print(f'          {args.codebook_path}')
        print(f'          {os.path.join(codebook_dir, args.codebook_name)}')
        print(f'          {os.path.join(processed_dir, args.codebook_name)}')
        print('        Run train_rqvae_user_sid_sinkhorn.py first, or pass '
              '--codebook-path explicitly.')
        return 1

    with open(codebook_path, 'r') as f:
        codebook = json.load(f)
    print(f'[INFO] Loaded {len(codebook)} user codes from {codebook_path}')

    # ── 2) id_mapping: lives under processed/ ──────────────────────────────
    id_mapping_path = os.path.join(processed_dir, 'id_mapping.json')
    if not os.path.exists(id_mapping_path):
        print(f'[ERROR] id_mapping.json not found: {id_mapping_path}')
        print('        Run the dataset preprocessing (Pipeline) first.')
        return 1

    with open(id_mapping_path, 'r') as f:
        id_mapping = json.load(f)
    if 'user2id' not in id_mapping:
        print(f'[ERROR] id_mapping.json has no "user2id" key '
              f'(keys: {list(id_mapping.keys())})')
        return 1
    user2id = id_mapping['user2id']
    print(f'[INFO] Loaded {len(user2id)} user mappings from {id_mapping_path}')

    # ── 3) Per-user PCA vectors: lives under processed/ ────────────────────
    user_emb_path = _first_existing([
        os.path.join(processed_dir, f'user_pca_embeddings_{args.pca_dim}d.npy'),
        os.path.join(processed_dir, 'user_pca_embeddings.npy'),
    ])
    if user_emb_path is None:
        # Fall back to any user_pca_embeddings_<d>d.npy
        import glob
        cands = sorted(glob.glob(
            os.path.join(processed_dir, 'user_pca_embeddings_*d.npy')))
        user_emb_path = cands[0] if cands else None
    if user_emb_path is None:
        print('[ERROR] User PCA embeddings not found in '
              f'{processed_dir}')
        print(f'        Run: python preprocess/encode_users.py '
              f'--category {args.category} --pca-dim {args.pca_dim}')
        return 1

    user_embs = np.load(user_emb_path)
    if user_embs.ndim != 2:
        print(f'[ERROR] Expected a 2-D array, got shape {user_embs.shape}')
        return 1
    n_users, D = user_embs.shape
    print(f'[INFO] Loaded user embeddings {user_embs.shape} from {user_emb_path}')
    if args.pca_dim != D:
        print(f'[WARN] --pca-dim={args.pca_dim} but the file is {D}-d; using {D}')

    # ── 4) Bucket users by (d0, d1) ────────────────────────────────────────
    group_members = defaultdict(list)     # gid -> [row, ...]
    missing_in_mapping = 0
    zero_rows = 0
    bad_digit = 0

    for asin, codes in codebook.items():
        if not isinstance(codes, (list, tuple)) or len(codes) < 2:
            bad_digit += 1
            continue
        row = user2id.get(asin)
        if row is None or row < 0 or row >= n_users:
            missing_in_mapping += 1
            continue
        if np.abs(user_embs[row]).sum() < 1e-8:
            zero_rows += 1          # [PAD] / unknown user
            continue

        d0, d1 = int(codes[0]), int(codes[1])
        if not (0 <= d0 < N_D0 and 0 <= d1 < N_D1):
            bad_digit += 1
            continue
        group_members[d0 * N_D1 + d1].append(row)

    n_assigned = sum(len(v) for v in group_members.values())
    print(f'[INFO] Assigned {n_assigned} users to '
          f'{len(group_members)}/{N_GROUPS} non-empty groups')
    if missing_in_mapping:
        print(f'[WARN] {missing_in_mapping} codebook users absent from user2id')
    if zero_rows:
        print(f'[WARN] {zero_rows} users have an all-zero embedding row (skipped)')
    if bad_digit:
        print(f'[WARN] {bad_digit} entries had malformed/out-of-range codes (skipped)')

    if n_assigned == 0:
        print('[ERROR] No usable users; nothing to average.')
        return 1

    # ── 5) Group means + fallback chain ───────────────────────────────────
    group_embs = np.zeros((N_GROUPS, D), dtype=np.float32)
    levels = np.zeros(N_GROUPS, dtype=np.int8)
    counts = np.zeros(N_GROUPS, dtype=np.int32)
    pending = []

    for gid in range(N_GROUPS):
        rows = group_members.get(gid, [])
        if len(rows) >= args.min_count:
            group_embs[gid] = user_embs[rows].mean(axis=0)
            levels[gid] = LEVEL_DIRECT
            counts[gid] = len(rows)
        else:
            pending.append(gid)

    # level 2: aggregate to the 32 d0 buckets
    if pending:
        pending_set = set(pending)
        for d0 in range(N_D0):
            rows = []
            for d1 in range(N_D1):
                gid = d0 * N_D1 + d1
                if gid in pending_set:
                    rows.extend(group_members.get(gid, []))
            if len(rows) >= args.min_count:
                mean = user_embs[rows].mean(axis=0)
                for d1 in range(N_D1):
                    gid = d0 * N_D1 + d1
                    if gid in pending_set:
                        group_embs[gid] = mean
                        levels[gid] = LEVEL_D0
                        counts[gid] = len(rows)
                        pending_set.discard(gid)
        pending = sorted(pending_set)

    # level 3: global mean
    if pending:
        usable = [r for rows in group_members.values() for r in rows]
        global_mean = user_embs[usable].mean(axis=0)
        for gid in pending:
            group_embs[gid] = global_mean
            levels[gid] = LEVEL_GLOBAL
            counts[gid] = len(usable)

    # ── 6) Report ─────────────────────────────────────────────────────────
    n_direct = int((levels == LEVEL_DIRECT).sum())
    n_d0 = int((levels == LEVEL_D0).sum())
    n_global = int((levels == LEVEL_GLOBAL).sum())
    print('[INFO] Group statistics:')
    print(f'       - {n_direct:5d} groups: direct mean (>={args.min_count} users)')
    print(f'       - {n_d0:5d} groups: d0-level aggregate ({N_D0} buckets)')
    print(f'       - {n_global:5d} groups: global mean')
    print(f'       - {N_GROUPS - n_direct} groups are NOT user-specific; '
          f'those tokens carry little individual signal.')

    # How distinguishable are the 2048 rows? A useful sanity check before
    # trusting the extra global K/V token.
    n_unique = len(np.unique(np.round(group_embs, 6), axis=0))
    print(f'[INFO] Distinct group vectors: {n_unique}/{N_GROUPS}')

    # ── 7) Save ───────────────────────────────────────────────────────────
    out_path = os.path.join(
        processed_dir, f'user_group_embeddings_{N_GROUPS}x{D}.npy')
    np.save(out_path, group_embs)
    print(f'[DONE] Saved group embeddings {group_embs.shape} -> {out_path}')

    meta = {
        'n_groups': N_GROUPS,
        'lattice': [N_D0, N_D1],
        'dim': int(D),
        'min_count': args.min_count,
        'direct_groups': n_direct,
        'd0_fallback_groups': n_d0,
        'global_fallback_groups': n_global,
        'distinct_vectors': int(n_unique),
        'assigned_users': int(n_assigned),
        'codebook_path': codebook_path,
        'id_mapping_path': id_mapping_path,
        'user_emb_path': user_emb_path,
    }
    meta_path = os.path.join(
        processed_dir, f'user_group_embeddings_{N_GROUPS}x{D}_meta.json')
    with open(meta_path, 'w') as f:
        json.dump(meta, f, indent=2)
    print(f'[DONE] Saved metadata -> {meta_path}')

    return 0


if __name__ == '__main__':
    sys.exit(main())
