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
        -> pretrained text encoder (SentenceTransformer) OR an embeddings API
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

    # 1a) encode with a local sentence-transformers checkpoint
    python3 preprocess/encode_users.py \
        --category Beauty \
        --model-path ../sentence-t5-base \
        --max-items 50 --pca-dim 512

    # 1b) or encode via an OpenAI-compatible embeddings API (no local model
    #     download needed; supports any base_url: OpenAI / SiliconFlow /
    #     DashScope / local vllm, and resumes from a checkpoint after breaks)
    OPENAI_API_KEY=sk-xxx OPENAI_BASE_URL=https://api.openai.com/v1 \
    python3 preprocess/encode_users.py \
        --category Beauty \
        --api-model text-embedding-3-large \
        --pca-dim 512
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


def build_all_prompts(user_seqs: dict, item_titles: dict, max_items: int, max_chars: int,
                      history_cut: int = 2):
    """-> (prompts: {user_asin: sentence}, stats: dict)

    ``history_cut`` drops the *last* N items of every user's full history
    before building the sentence, so that the val/test targets (the last two
    interactions under leave-one-out) never leak into the user profile.
    ``history_cut=0`` restores the old full-history behaviour.
    """
    prompts = {}
    n_missing_items = 0
    n_empty_users = 0
    n_truncated_users = 0
    n_cut_empty = 0
    for user, full_seq in user_seqs.items():
        seq = full_seq[: len(full_seq) - history_cut] if history_cut > 0 else full_seq
        if len(seq) == 0:
            # history entirely consumed by the cut (user had <= history_cut items)
            n_cut_empty += 1
            continue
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
        "n_users_dropped_by_history_cut": n_cut_empty,
        "history_cut": history_cut,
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


# ------------------------------------------------------------------ api encoding

def _safe_model_name(model: str) -> str:
    keep = [c if (c.isalnum() or c in "-_.") else "-" for c in model]
    return "".join(keep).strip("-")[:80] or "api-model"


def api_checkpoint_dir(category: str, model: str) -> Path:
    return processed_dir_for(category) / "api_checkpoints" / _safe_model_name(model)


def load_api_checkpoint(ckpt_dir: Path, model: str):
    """-> ({user_asin: row_index}, dim) of everything finished so far."""
    meta_path = ckpt_dir / "meta.json"
    if not meta_path.exists():
        return {}, None
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    if meta.get("model") != model:
        raise SystemExit(
            f"[ERROR] checkpoint at {ckpt_dir} was built with model "
            f"'{meta.get('model')}' but you requested '{model}'. Mixing "
            "embedding models corrupts the matrix - delete that directory "
            "or keep using one model per category."
        )
    done = {}
    index_path = ckpt_dir / "index.jsonl"
    if index_path.exists():
        with open(index_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rec = json.loads(line)
                    done[rec["user"]] = rec["row"]
    return done, meta.get("dim")


def append_api_checkpoint(ckpt_dir: Path, model: str, users_batch, emb_batch, dim: int):
    """Append one *successful* batch to the checkpoint.

    Layout under ``processed/api_checkpoints/{safe_model}/``:
        meta.json     {"model": ..., "dim": ...}
        rows.f32      raw float32, one row per user embedding
        index.jsonl   one ``{"user": ..., "row": n}`` per finished user

    Rows are written before the index lines, so a crash in between only
    leaves unreferenced trailing rows (harmless). Row indices are derived
    from the rows.f32 file size, which stays correct even with orphans.
    """
    import numpy as np

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    rows_path = ckpt_dir / "rows.f32"
    if not (ckpt_dir / "meta.json").exists():
        with open(ckpt_dir / "meta.json", "w", encoding="utf-8") as f:
            json.dump({"model": model, "dim": dim}, f)

    with open(rows_path, "ab") as f:
        f.write(np.asarray(emb_batch, dtype=np.float32).tobytes())
    batch_start = rows_path.stat().st_size // (4 * dim) - len(users_batch)
    with open(ckpt_dir / "index.jsonl", "a", encoding="utf-8") as f:
        for i, user in enumerate(users_batch):
            f.write(json.dumps({"user": user, "row": batch_start + i}) + "\n")


def read_api_rows(ckpt_dir: Path, dim: int):
    import numpy as np
    return np.fromfile(ckpt_dir / "rows.f32", dtype=np.float32).reshape(-1, dim)


def encode_texts_api(users, texts, model, api_key, base_url, batch_size,
                     ckpt_dir, max_retries=3):
    """Encode via an OpenAI-compatible embeddings API, resumable.

    Returns a numpy (N, dim) float32 matrix aligned with ``users``.
    Interrupted runs can simply be re-executed: already encoded users are
    read back from the checkpoint and never re-billed.
    """
    import time

    import numpy as np
    try:
        from openai import OpenAI
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise ImportError("openai SDK is required for --api-model: pip install openai") from exc

    done, ckpt_dim = load_api_checkpoint(ckpt_dir, model)
    pending = [(u, t) for u, t in zip(users, texts) if u not in done]
    print(f"[API] model={model}  base_url={base_url or 'default'}  "
          f"checkpoint={ckpt_dir}")
    print(f"[API] already encoded: {len(done)}   pending: {len(pending)}   "
          f"batch_size={batch_size}")

    if pending:
        client = OpenAI(api_key=api_key, **({"base_url": base_url} if base_url else {}))
        for start in range(0, len(pending), batch_size):
            batch = pending[start:start + batch_size]
            batch_users = [u for u, _ in batch]
            batch_texts = [t for _, t in batch]

            emb = None
            for attempt in range(1, max_retries + 1):
                try:
                    resp = client.embeddings.create(input=batch_texts, model=model)
                    data = sorted(resp.data, key=lambda d: getattr(d, "index", 0))
                    if len(data) != len(batch_texts):
                        raise ValueError(
                            f"API returned {len(data)} embeddings for "
                            f"{len(batch_texts)} inputs"
                        )
                    emb = np.asarray([d.embedding for d in data], dtype=np.float32)
                    break
                except Exception as exc:  # noqa: BLE001 - want retry on anything
                    if attempt == max_retries:
                        raise
                    wait = 5 * attempt
                    print(f"[API] batch {start}-{start + len(batch)} failed "
                          f"({attempt}/{max_retries}): {exc} -> retry in {wait}s")
                    time.sleep(wait)

            dim = int(emb.shape[1])
            if ckpt_dim is None:
                ckpt_dim = dim
            if dim != ckpt_dim:
                raise SystemExit(
                    f"[ERROR] embedding dim changed mid-run: "
                    f"checkpoint={ckpt_dim}, api={dim}"
                )
            append_api_checkpoint(ckpt_dir, model, batch_users, emb, dim)
            print(f"[API] {start + len(batch)}/{len(pending)} pending encoded "
                  f"(dim={dim})")

    if ckpt_dim is None:
        raise SystemExit("[ERROR] nothing encoded and no usable checkpoint")

    done, _ = load_api_checkpoint(ckpt_dir, model)
    rows = read_api_rows(ckpt_dir, ckpt_dim)
    embeddings = np.stack([rows[done[u]] for u in users]).astype(np.float32)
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
    parser.add_argument("--history-cut", type=int, default=2,
                        help="Drop the last N items of every user's history before "
                             "building the profile sentence (leakage guard for "
                             "leave-one-out: test/val targets are the last 1-2 "
                             "interactions). 0 restores the old full-history "
                             "behaviour")
    parser.add_argument("--limit-users", type=int, default=0,
                        help="Only encode the first N users (debug)")
    parser.add_argument("--dry-run", action="store_true",
                        help="Only build prompts and print stats, no model needed")

    # ---- API mode (alternative to a local sentence-transformers model) ----
    parser.add_argument("--api-model", type=str, default=None,
                        help="Encode via an OpenAI-compatible embeddings API instead of "
                             "a local model, e.g. text-embedding-3-large. Mutually "
                             "exclusive with --model-path usage")
    parser.add_argument("--api-key", type=str, default=os.environ.get("OPENAI_API_KEY"),
                        help="API key (default: env OPENAI_API_KEY)")
    parser.add_argument("--base-url", type=str, default=os.environ.get("OPENAI_BASE_URL"),
                        help="OpenAI-compatible endpoint (default: env OPENAI_BASE_URL), "
                             "e.g. https://api.siliconflow.cn/v1 or a local vllm server")
    parser.add_argument("--api-batch-size", type=int, default=100,
                        help="Users per embeddings request")
    parser.add_argument("--max-retries", type=int, default=3,
                        help="Retries per API batch before giving up")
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

    if args.history_cut and args.history_cut > 0:
        print(f"[INFO] history-cut: dropping last {args.history_cut} items per user "
              f"(leakage guard for leave-one-out)")

    prompts, stats = build_all_prompts(
        user_seqs, item_titles, args.max_items, args.max_chars,
        history_cut=args.history_cut)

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

    users = list(prompts.keys())
    texts = [prompts[u] for u in users]

    if args.api_model:
        if not args.api_key:
            raise SystemExit("[ERROR] --api-model requires --api-key or env OPENAI_API_KEY")
        model_label = f"api:{args.api_model}"
        stats["encoder"] = "api"
        print(f"[INFO] encoder: {model_label}  batch: {args.api_batch_size}")
        embeddings = encode_texts_api(
            users=users,
            texts=texts,
            model=args.api_model,
            api_key=args.api_key,
            base_url=args.base_url,
            batch_size=args.api_batch_size,
            ckpt_dir=api_checkpoint_dir(category, args.api_model),
            max_retries=args.max_retries,
        )
    else:
        model_label = args.model_path
        stats["encoder"] = "local"
        device = args.device
        if device is None:
            try:
                import torch
                device = "cuda" if torch.cuda.is_available() else "cpu"
            except ImportError:
                device = "cpu"
        print(f"[INFO] encoder: {model_label}  device: {device}  batch: {args.batch_size}")
        embeddings = encode_texts(texts, model_label, device, args.batch_size)

    print(f"[INFO] encoded: {embeddings.shape}")

    save_outputs(
        category=category,
        prompts=prompts,
        embeddings=embeddings,
        model_path=model_label,
        pca_dim=args.pca_dim,
        stats=stats,
    )
    print("[DONE] user embeddings ready for user-SID training: "
          f"python3 train_rqvae_user_sid.py --category {category}")


if __name__ == "__main__":
    main()
