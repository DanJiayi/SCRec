#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Encode user purchase histories into user-level text embeddings (Plan C).

Plan C means: no LLM distillation. Each user's behaviour history is flattened
into a single sentence made of item titles, encoded by a pretrained text
encoder (sentence-transformers), and stored in the same layout as the
item-level text embeddings so that the existing RQ-VAE toolchain can be reused
to learn a user Semantic ID.

Pipeline
--------
    all_item_seqs.json + item_plain_text.txt
        -> "The user has purchased: t1, t2, ..., tN."
        -> pretrained text encoder (SentenceTransformer)
        -> user-level vectors

Outputs (under ``cache/AmazonReviews2014/{category}/processed/``)
----------------------------------------------------------------
    user_embeddings.json            {user_asin: [[vector]]}
                                    -> feed to
                                       ``load_item_embeddings_from_json(path, emb_index=0)``
    user_embeddings.sent_emb        float32 matrix, row i == user id i,
                                    row 0 is the zero [PAD] row (same
                                    convention as ``*.sent_emb`` for items)
    user_embeddings_meta.json       model / dims / coverage / row order info
    user_pca_embeddings_{d}d.npy    optional PCA matrix (same row order,
                                    [PAD] row kept as zeros)

Example
-------
    # 0) offline check of the prompts, no torch / no model needed
    python3 preprocess/encode_users.py --category Beauty --dry-run

    # 1) encode with a local sentence-transformers checkpoint
    python3 preprocess/encode_users.py \
        --category Beauty \
        --model-path ../sentence-t5-base \
        --max-items 50 --pca-dim 512
"""

import argparse
import json
import os
from pathlib import Path

# ------------------------------------------------------------------ constants

DEFAULT_CATEGORIES = ["Beauty", "Sports_and_Outdoors", "Toys_and_Games"]

PROCESSED_DIR_TMPL = "cache/AmazonReviews2014/{category}/processed"

# titles that carry no information
_EMPTY_TITLES = {"", "na", "n/a", "none", "null", "unknown"}


# ------------------------------------------------------------------ io helpers

def processed_dir_for(category: str) -> Path:
    return Path(PROCESSED_DIR_TMPL.format(category=category))


def load_user_seqs(path: Path) -> dict:
    """all_item_seqs.json -> {user_asin: [item_asin, ...]} (time ascending)."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_item_titles(path: Path) -> dict:
    """item_plain_text.txt -> {item_asin: title}."""
    titles = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or " " not in line:
                continue
            asin, rest = line.split(" ", 1)
            if "title:" in rest:
                title = rest.split("title:")[1].split(";")[0].strip()
            else:
                title = ""
            titles[asin] = title
    return titles


def load_id2user(category: str):
    """id_mapping.json -> id2user list (index 0 is '[PAD]'), or None."""
    path = processed_dir_for(category) / "id_mapping.json"
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as f:
        mapping = json.load(f)
    return mapping.get("id2user")


# ------------------------------------------------------------------ prompt

def build_user_sentence(titles, max_items: int = 50, max_chars: int = 2000):
    """Flatten a purchase history into one sentence.

    Returns ``(sentence, truncated)`` where ``sentence`` is None when every
    title is empty, and ``truncated`` tells whether history had to be dropped
    (either by ``max_items`` or by the ``max_chars`` budget).

    Titles are item names only (e.g. "avenir round spoke wrench"). Commas
    inside a title are left untouched, they simply read as part of the list.

    Both limits keep the *most recent* items (recency > long-tail history).
    ``max_chars`` matters because the encoder window is ~512 tokens: a silent
    truncation inside the encoder is much worse than dropping old items here.
    """
    all_titles = [t.strip() for t in titles if t and t.strip().lower() not in _EMPTY_TITLES]
    if not all_titles:
        return None, False

    kept = all_titles[-max_items:]
    truncated = len(kept) < len(all_titles)
    while len(kept) > 1 and len(", ".join(kept)) > max_chars:
        kept.pop(0)
        truncated = True

    sentence = "The user has purchased: " + ", ".join(kept) + "."
    return sentence, truncated


def build_all_prompts(user_seqs: dict, item_titles: dict, max_items: int, max_chars: int):
    """-> (prompts: {user_asin: sentence}, stats: dict)"""
    prompts = {}
    n_missing_items = 0
    n_empty_users = 0
    n_truncated_users = 0
    for user, seq in user_seqs.items():
        titles = []
        for asin in seq:
            title = item_titles.get(asin)
            if title is None:
                n_missing_items += 1
                continue
            titles.append(title)
        sentence, truncated = build_user_sentence(
            titles, max_items=max_items, max_chars=max_chars)
        if sentence is None:
            n_empty_users += 1
            continue
        prompts[user] = sentence
        n_truncated_users += int(truncated)

    lengths = [len(p) for p in prompts.values()] or [0]
    stats = {
        "n_users_total": len(user_seqs),
        "n_users_encoded": len(prompts),
        "n_users_empty": n_empty_users,
        "n_users_truncated": n_truncated_users,
        "n_items_missing_title": n_missing_items,
        "max_items_per_prompt": max_items,
        "max_chars_per_prompt": max_chars,
        "prompt_chars_mean": round(sum(lengths) / len(lengths), 1),
        "prompt_chars_max": max(lengths),
        # rough proxy: ~4 chars/token for English, sentence-t5 handles 512
        "prompt_tokens_est_max": max(lengths) // 4,
    }
    return prompts, stats


# ------------------------------------------------------------------ encoding

def encode_texts(texts, model_path: str, device: str, batch_size: int):
    """Lazy-imported so that ``--dry-run`` works without torch installed."""
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise ImportError(
            "sentence-transformers is required for encoding: "
            "pip install sentence-transformers"
        ) from exc

    model = SentenceTransformer(model_path).to(device)
    embeddings = model.encode(
        texts,
        convert_to_numpy=True,
        batch_size=batch_size,
        show_progress_bar=True,
        device=device,
    )
    return embeddings


# ------------------------------------------------------------------ storage

def save_outputs(category: str, prompts: dict, embeddings, model_path: str,
                 pca_dim: int, stats: dict):
    import numpy as np  # lazy, keeps --dry-run dependency-free

    processed_dir = processed_dir_for(category)
    user_order = list(prompts.keys())
    emb_map = {user: embeddings[i] for i, user in enumerate(user_order)}
    raw_dim = int(embeddings.shape[1])

    # ---- 1) dict json, compatible with load_item_embeddings_from_json ----
    json_path = processed_dir / "user_embeddings.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump({u: [emb.tolist()] for u, emb in emb_map.items()}, f)
    print(f"[SAVE] user vectors (dict): {json_path}")

    # ---- 2) binary matrix row-aligned with id_mapping['user2id'] ----
    id2user = load_id2user(category)
    if id2user is not None:
        row_users = id2user[1:]  # drop [PAD]
        missing = [u for u in row_users if u not in emb_map]
        matrix = np.zeros((len(row_users) + 1, raw_dim), dtype=np.float32)
        for row, user in enumerate(row_users, start=1):
            emb = emb_map.get(user)
            if emb is not None:
                matrix[row] = emb
        row_alignment = "id_mapping.json:id2user[1:]"
        if missing:
            print(f"[WARN] {len(missing)} users in id_mapping have no history "
                  f"embedding; their rows stay zero (first 3: {missing[:3]})")
    else:
        row_users = user_order
        matrix = np.zeros((len(row_users) + 1, raw_dim), dtype=np.float32)
        for row, user in enumerate(row_users, start=1):
            matrix[row] = emb_map[user]
        missing = []
        row_alignment = "sorted_user_order"

    sent_emb_path = processed_dir / "user_embeddings.sent_emb"
    matrix.tofile(sent_emb_path)
    print(f"[SAVE] user vectors (matrix {matrix.shape}): {sent_emb_path}")

    # ---- 3) optional PCA (fit on real users only, [PAD] row stays zero) ----
    pca_path = None
    if pca_dim and 0 < pca_dim < raw_dim:
        try:
            from sklearn.decomposition import PCA
        except ImportError as exc:  # pragma: no cover
            raise ImportError("scikit-learn is required for --pca-dim") from exc

        real_rows = matrix[1:]
        valid = real_rows.any(axis=1)
        pca = PCA(n_components=pca_dim)
        reduced = pca.fit_transform(real_rows[valid])
        print(f"[PCA] {raw_dim} -> {pca_dim}, "
              f"explained variance = {pca.explained_variance_ratio_.sum():.4f}, "
              f"fit on {int(valid.sum())}/{len(real_rows)} users")

        pca_matrix = np.zeros((matrix.shape[0], pca_dim), dtype=np.float32)
        # NOTE: boolean masking on a slice view returns a copy, so assign by index
        pca_matrix[np.flatnonzero(valid) + 1] = reduced
        pca_path = processed_dir / f"user_pca_embeddings_{pca_dim}d.npy"
        np.save(pca_path, pca_matrix)
        print(f"[SAVE] user vectors (pca {pca_matrix.shape}): {pca_path}")

    # ---- 4) meta ----
    meta = {
        "category": category,
        "embedding_model": model_path,
        "raw_dim": raw_dim,
        "pca_dim": pca_dim if pca_path is not None else None,
        "row_alignment": row_alignment,
        "num_rows_in_matrix": int(matrix.shape[0]),
        "pad_row_is_zero": True,
        "encoded_users": user_order,
        "missing_users": missing,
        **stats,
        "files": {
            "dict_json": str(json_path),
            "sent_emb": str(sent_emb_path),
            "pca_npy": str(pca_path) if pca_path is not None else None,
        },
    }
    meta_path = processed_dir / "user_embeddings_meta.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"[SAVE] meta: {meta_path}")
    return meta


# ------------------------------------------------------------------ main

def main():
    parser = argparse.ArgumentParser(
        description="Encode user purchase histories (item titles) into user-level text embeddings"
    )
    parser.add_argument("--category", type=str, default="Beauty",
                        help=f"Dataset category, one of {DEFAULT_CATEGORIES}")
    parser.add_argument("--max-items", type=int, default=50,
                        help="Keep at most this many *most recent* items in the prompt")
    parser.add_argument("--max-chars", type=int, default=2000,
                        help="Character budget of the prompt (~4 chars/token); "
                             "oldest items are dropped when exceeded")
    parser.add_argument("--model-path", type=str,
                        default=os.environ.get("SENT_EMB_MODEL", "sentence-transformers/sentence-t5-base"),
                        help="Local sentence-transformers checkpoint or HF id")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", type=str, default=None,
                        help="cuda / cpu, auto-detect by default")
    parser.add_argument("--pca-dim", type=int, default=512,
                        help="PCA output dim, 0 to disable")
    parser.add_argument("--limit-users", type=int, default=0,
                        help="Only encode the first N users (debug)")
    parser.add_argument("--dry-run", action="store_true",
                        help="Only build prompts and print stats, no model needed")
    args = parser.parse_args()

    category = args.category
    processed_dir = processed_dir_for(category)
    seq_path = processed_dir / "all_item_seqs.json"
    txt_path = processed_dir / "item_plain_text.txt"
    if not seq_path.exists() or not txt_path.exists():
        raise SystemExit(f"[ERROR] missing {seq_path} or {txt_path}")

    print(f"[INFO] category: {category}")
    print(f"[INFO] user seqs: {seq_path}")
    print(f"[INFO] item text: {txt_path}")

    user_seqs = load_user_seqs(seq_path)
    item_titles = load_item_titles(txt_path)
    print(f"[INFO] users: {len(user_seqs)}, items with title: {len(item_titles)}")

    if args.limit_users and args.limit_users > 0:
        user_seqs = dict(list(user_seqs.items())[:args.limit_users])
        print(f"[INFO] --limit-users: keep {len(user_seqs)} users")

    prompts, stats = build_all_prompts(
        user_seqs, item_titles, args.max_items, args.max_chars)

    print("=" * 78)
    print("[STATS]")
    for key, value in stats.items():
        print(f"  {key:>24}: {value}")
    print("=" * 78)
    sample_user = next(iter(prompts), None)
    if sample_user is not None:
        print(f"[SAMPLE] user={sample_user}")
        print(prompts[sample_user][:1000])
        print("=" * 78)

    if not prompts:
        raise SystemExit("[ERROR] no user prompt could be built")

    if args.dry_run:
        print("[dry-run] prompts built, skipping encoding.")
        return

    device = args.device
    if device is None:
        try:
            import torch
            device = "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            device = "cpu"
    print(f"[INFO] encoder: {args.model_path}  device: {device}  batch: {args.batch_size}")

    users = list(prompts.keys())
    texts = [prompts[u] for u in users]
    embeddings = encode_texts(texts, args.model_path, device, args.batch_size)
    print(f"[INFO] encoded: {embeddings.shape}")

    save_outputs(
        category=category,
        prompts=prompts,
        embeddings=embeddings,
        model_path=args.model_path,
        pca_dim=args.pca_dim,
        stats=stats,
    )
    print("[DONE] user embeddings ready for user-SID training: "
          f"python3 train_rqvae_user_sid.py --category {category}")


if __name__ == "__main__":
    main()
