#!/usr/bin/env python3
"""
Compute group-averaged user embeddings for the 2048-slot lattice.

Groups users by the first two digits of their Sinkhorn codebook
(32 × 64 = 2048 groups) and computes the mean of their PCA embeddings.

Fallback chain for under-populated groups:
  - Below min_count → aggregate to the 32 first-digit groups
  - Still below min_count → use the global mean

Usage:
    python preprocess/compute_group_embeddings.py --category Beauty --pca-dim 512 --min-count 5
"""

import argparse
import json
import os
import numpy as np
from collections import defaultdict


def main():
    parser = argparse.ArgumentParser(description='Compute group-averaged user embeddings')
    parser.add_argument('--category', type=str, default='Beauty',
                        help='Amazon category name')
    parser.add_argument('--cache-dir', type=str, default='cache',
                        help='Cache directory root')
    parser.add_argument('--pca-dim', type=int, default=512,
                        help='Dimension of the PCA embeddings to load')
    parser.add_argument('--min-count', type=int, default=5,
                        help='Minimum users per group before fallback')
    parser.add_argument('--codebook-name', type=str, default='codebook-user-sinkhorn.json',
                        help='User codebook filename')
    args = parser.parse_args()

    processed_dir = os.path.join(
        args.cache_dir, 'AmazonReviews2014', args.category, 'processed')

    # ── Load codebook ──────────────────────────────────────────────────────
    codebook_path = os.path.join(processed_dir, args.codebook_name)
    if not os.path.exists(codebook_path):
        print(f'[ERROR] Codebook not found: {codebook_path}')
        print('        Run train_rqvae_user_sid_sinkhorn.py first.')
        return 1

    with open(codebook_path, 'r') as f:
        codebook = json.load(f)
    print(f'[INFO] Loaded {len(codebook)} user codes from {codebook_path}')

    # ── Load id_mapping ────────────────────────────────────────────────────
    id_mapping_path = os.path.join(processed_dir, 'id_mapping.json')
    if not os.path.exists(id_mapping_path):
        print(f'[ERROR] id_mapping.json not found: {id_mapping_path}')
        return 1

    with open(id_mapping_path, 'r') as f:
        id_mapping = json.load(f)
    user2id = id_mapping['user2id']
    print(f'[INFO] Loaded {len(user2id)} user mappings from {id_mapping_path}')

    # ── Load user PCA embeddings ───────────────────────────────────────────
    user_emb_path = os.path.join(processed_dir, f'user_pca_embeddings_{args.pca_dim}d.npy')
    if not os.path.exists(user_emb_path):
        print(f'[ERROR] User embeddings not found: {user_emb_path}')
        print('        Run encode_users.py --pca-dim {args.pca_dim} first.')
        return 1

    user_embs = np.load(user_emb_path)  # [n_users, D]
    print(f'[INFO] Loaded user embeddings {user_embs.shape} from {user_emb_path}')
    n_users, D = user_embs.shape

    if args.pca_dim != D:
        print(f'[WARN] Requested pca_dim={args.pca_dim} but file has {D} dims; using {D}')

    # ── Assign users to 2048 groups ────────────────────────────────────────
    # group_id = codes[0] * 64 + codes[1]  where codes[0] ∈ [0,31], codes[1] ∈ [0,63]
    group_members = defaultdict(list)  # group_id -> list of user row indices

    missing_in_mapping = 0
    for asin, codes in codebook.items():
        if asin not in user2id:
            missing_in_mapping += 1
            continue
        row = user2id[asin]
        if row < 0 or row >= n_users:
            continue
        # Check if the row is non-zero (valid user)
        if np.abs(user_embs[row]).sum() < 1e-8:
            continue

        d0, d1 = codes[0], codes[1]
        group_id = d0 * 64 + d1
        group_members[group_id].append(row)

    if missing_in_mapping > 0:
        print(f'[WARN] {missing_in_mapping} users in codebook not found in user2id')

    print(f'[INFO] Assigned {sum(len(v) for v in group_members.values())} users '
          f'to {len(group_members)} non-empty groups (out of 2048 possible)')

    # ── Compute group means with fallback ──────────────────────────────────
    group_embs = np.zeros((2048, D), dtype=np.float32)
    group_counts = np.zeros(2048, dtype=np.int32)
    fallback_to_d0 = []
    fallback_to_global = []

    for gid in range(2048):
        if gid in group_members and len(group_members[gid]) >= args.min_count:
            rows = group_members[gid]
            group_embs[gid] = user_embs[rows].mean(axis=0)
            group_counts[gid] = len(rows)
        else:
            # Mark for fallback
            fallback_to_d0.append(gid)

    # ── First-level fallback: aggregate to 32 d0-groups ────────────────────
    if fallback_to_d0:
        d0_groups = defaultdict(list)
        for gid in fallback_to_d0:
            d0 = gid // 64
            d0_groups[d0].extend(group_members.get(gid, []))

        for d0 in range(32):
            if d0 in d0_groups and len(d0_groups[d0]) >= args.min_count:
                d0_mean = user_embs[d0_groups[d0]].mean(axis=0)
                # Apply this mean to all (d0, *) groups that were below threshold
                for d1 in range(64):
                    gid = d0 * 64 + d1
                    if gid in fallback_to_d0:
                        group_embs[gid] = d0_mean
                        group_counts[gid] = -len(d0_groups[d0])  # negative = d0 fallback
                        fallback_to_d0.remove(gid)

    # ── Second-level fallback: global mean ─────────────────────────────────
    if fallback_to_d0:
        all_valid = []
        for rows in group_members.values():
            all_valid.extend(rows)
        if all_valid:
            global_mean = user_embs[all_valid].mean(axis=0)
        else:
            global_mean = np.zeros(D, dtype=np.float32)
        for gid in fallback_to_d0:
            group_embs[gid] = global_mean
            group_counts[gid] = -1  # negative = global fallback

    # ── Report statistics ──────────────────────────────────────────────────
    direct = (group_counts > 0).sum()
    d0_fb = ((group_counts < 0) & (group_counts > -100000)).sum()
    global_fb = (group_counts == -1).sum()
    print(f'[INFO] Group statistics:')
    print(f'       - {direct} groups use direct mean (>= {args.min_count} users)')
    print(f'       - {d0_fb} groups fell back to d0-level aggregate')
    print(f'       - {global_fb} groups fell back to global mean')

    # ── Save results ───────────────────────────────────────────────────────
    out_path = os.path.join(processed_dir, f'user_group_embeddings_{2048}x{D}.npy')
    np.save(out_path, group_embs)
    print(f'[DONE] Saved group embeddings {group_embs.shape} to {out_path}')

    meta = {
        'n_groups': 2048,
        'dim': int(D),
        'min_count': args.min_count,
        'direct_groups': int(direct),
        'd0_fallback_groups': int(d0_fb),
        'global_fallback_groups': int(global_fb),
        'codebook_path': codebook_path,
        'user_emb_path': user_emb_path,
    }
    meta_path = os.path.join(processed_dir, f'user_group_embeddings_{2048}x{D}_meta.json')
    with open(meta_path, 'w') as f:
        json.dump(meta, f, indent=2)
    print(f'[DONE] Saved metadata to {meta_path}')

    return 0


if __name__ == '__main__':
    exit(main())
