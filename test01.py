#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
把 AmazonReviews2014 各子类目（默认 Beauty + Sports_and_Outdoors）下单个用户的交互历史
+ 伪造的用户画像（年龄/性别）拼成一段文本 prompt，喂给 decoder-only 预训练模型
（如 Llama，通过 OpenAI 兼容 API 调用），并打印输出。

数据结构（来自 SCRec/cache/AmazonReviews2014/{category}/processed）：
  - all_item_seqs.json    : {user_asin: [item_asin, ...]} 按时间升序的交互序列
  - item_plain_text.txt   : 每行 "item_asin title: xxx; brand: ...; categories: ..."

用法：
  # 只打印 prompt，不调用 API（不需要 key，先用它确认数据是否正确）
  python research/test/text_rep.py --dry-run

  # 每个类目各抽 1 个用户（默认 Beauty + Sports_and_Outdoors）
  python research/test/text_rep.py --dry-run --max-items 10

  # 只跑一个类目 / 指定用户
  python research/test/text_rep.py --dry-run --category Beauty --user A1YJEY40YUW4SE

  # 真实调用（任意 OpenAI 兼容端点：Groq / Together / OpenRouter / 本地 vllm、ollama）
  export OPENAI_API_KEY=sk-xxx
  export OPENAI_BASE_URL=https://api.groq.com/openai/v1       # 可选
  export OPENAI_MODEL=llama-3.1-8b-instruct                   # 可选
  python research/test/text_rep.py --age 24 --gender female
"""

import os
import json
import argparse
import random
from pathlib import Path


# ---------------------------------------------------------------- 路径与数据加载
REPO_ROOT = Path(__file__).resolve().parents[2]          # .../repo
CACHE_ROOT = REPO_ROOT / "SCRec" / "cache" / "AmazonReviews2014"
DEFAULT_CATEGORIES = ["Beauty", "Sports_and_Outdoors"]


def data_dir_for(category: str) -> Path:
    """category -> .../AmazonReviews2014/{category}/processed"""
    return CACHE_ROOT / category / "processed"


def load_item_titles(item_plain_text_path: Path) -> dict:
    """item_plain_text.txt -> {asin: title}"""
    titles = {}
    with open(item_plain_text_path, "r", encoding="utf-8") as f:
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


def load_item_seqs(seq_path: Path) -> dict:
    """all_item_seqs.json -> {user: [asin, ...]}"""
    with open(seq_path, "r", encoding="utf-8") as f:
        return json.load(f)


def pick_user(item_seqs: dict, user: str = None, min_len: int = 10, seed: int = 0) -> str:
    """指定用户，或随机挑一个交互数 >= min_len 的用户（固定 seed 保证可复现）"""
    if user:
        if user not in item_seqs:
            raise KeyError(f"user '{user}' 不在 all_item_seqs 中")
        return user
    candidates = sorted(u for u, seq in item_seqs.items() if len(seq) >= min_len)
    if not candidates:
        raise ValueError(f"没有交互数 >= {min_len} 的用户")
    return random.Random(seed).choice(candidates)


# ---------------------------------------------------------------- Prompt 构造
def build_prompt(titles: list, age: int, gender: str, max_items: int = 20) -> str:
    """
    模板（英文）：
      This is a 24-year-old female user. In the past, this user purchased A, B, C, D.
      Please distill this user's profile ...
    """
    kept = [t for t in titles if t and t.lower() != "na"][-max_items:]  # 只保留最近 max_items 条
    pronoun = "she" if gender.lower().startswith("f") else "he"
    possessive = "her" if pronoun == "she" else "his"
    history = ", ".join(kept)

    prompt = (
        f"This is a {age}-year-old {gender} user. "
        f"In the past, {pronoun} purchased: {history}. "
        f"Please distill this user's profile, including {possessive} likely interests, "
        f"price sensitivity, brand preference, and shopping habits."
    )
    return prompt


# ---------------------------------------------------------------- LLM 调用
def call_llm(prompt: str, model: str, api_key: str, base_url: str = None,
             temperature: float = 0.7, max_tokens: int = 512) -> str:
    """调用任意 OpenAI 兼容的 chat completions 接口（Llama / Qwen / GPT 均可）"""
    try:
        from openai import OpenAI
    except ImportError:
        raise ImportError("需要安装 openai SDK：pip install openai")

    client = OpenAI(api_key=api_key, **({"base_url": base_url} if base_url else {}))
    resp = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": "You are a user-profiling assistant for a recommender system."},
            {"role": "user", "content": prompt},
        ],
        temperature=temperature,
        max_tokens=max_tokens,
    )
    return resp.choices[0].message.content


# ---------------------------------------------------------------- main
def add_category_parser(p: argparse.ArgumentParser):
    p.add_argument(
        "--category", type=str, default=",".join(DEFAULT_CATEGORIES),
        help="逗号分隔的类目名，默认 Beauty,Sports_and_Outdoors（对应 cache 下的子目录名）",
    )


def main():
    parser = argparse.ArgumentParser(
        description="Build one user-profile prompt per category from AmazonReviews2014 and query an LLM"
    )
    add_category_parser(parser)
    parser.add_argument("--user", type=str, default=None,
                        help="指定 user_asin（仅当 --category 只有一个类目时可用）")
    parser.add_argument("--min-len", type=int, default=10, help="随机挑选用户时的最小交互数")
    parser.add_argument("--max-items", type=int, default=20, help="prompt 中最多列出最近多少件商品")
    parser.add_argument("--seed", type=int, default=0, help="随机选用户的 seed（每个类目按序 +1 偏移）")
    parser.add_argument("--age", type=int, default=24, help="伪造的年龄（数据集中无此字段）")
    parser.add_argument("--gender", type=str, default="male", help="伪造的性别（female / male）")
    parser.add_argument("--model", type=str, default=os.environ.get("OPENAI_MODEL", "llama-3.1-8b-instruct"))
    parser.add_argument("--base-url", type=str, default=os.environ.get("OPENAI_BASE_URL"))
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--dry-run", action="store_true", help="只打印 prompt，不调用 API")
    args = parser.parse_args()

    categories = [c.strip() for c in args.category.split(",") if c.strip()]
    if not categories:
        raise SystemExit("--category 不能为空")
    if args.user and len(categories) > 1:
        raise SystemExit("--user 只能配合单个 --category 使用，例如 --category Beauty --user A1YJEY40YUW4SE")

    # ---- 每个类目各抽 1 条 prompt（保证不同类目抽到不同用户）
    samples = []
    for idx, category in enumerate(categories):
        data_dir = data_dir_for(category)
        seq_path = data_dir / "all_item_seqs.json"
        txt_path = data_dir / "item_plain_text.txt"
        if not seq_path.exists() or not txt_path.exists():
            raise SystemExit(f"[skip] {category}: 缺少 {seq_path} 或 {txt_path}")

        item_seqs = load_item_seqs(seq_path)
        titles_map = load_item_titles(txt_path)

        user = pick_user(item_seqs, args.user, args.min_len, args.seed + idx)
        seq = item_seqs[user]
        titles = [titles_map.get(asin, "") for asin in seq]
        prompt = build_prompt(titles, args.age, args.gender, args.max_items)
        samples.append({"category": category, "user": user, "raw_len": len(seq),
                        "used": min(len(titles), args.max_items), "prompt": prompt})

        print("=" * 78)
        print(f"[category]    {category}")
        print(f"[user]        {user}")
        print(f"[raw seq len] {len(seq)} items  ->  used {samples[-1]['used']} in prompt")
        print("=" * 78)
        print("[prompt]")
        print(prompt)
        print("=" * 78)

    if args.dry_run:
        print(f"[dry-run] 共 {len(samples)} 条 prompt，已跳过 API 调用。"
              "去掉 --dry-run 并配置 OPENAI_API_KEY 即可得到画像输出。")
        return

    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise SystemExit(
            "未检测到 OPENAI_API_KEY。\n"
            "  方案 A：export OPENAI_API_KEY=sk-xxx && export OPENAI_BASE_URL=https://api.groq.com/openai/v1\n"
            "  方案 B：本地起 vllm/ollama 后 export OPENAI_API_KEY=dummy OPENAI_BASE_URL=http://localhost:8000/v1\n"
            "  方案 C：先用 --dry-run 检查 prompt 是否正确"
        )

    print(f"[llm] model={args.model}  base_url={args.base_url or 'default openai endpoint'}")
    for s in samples:
        output = call_llm(s["prompt"], args.model, api_key, args.base_url, args.temperature)
        print("=" * 78)
        print(f"[output][{s['category']}][{s['user']}]")
        print(output)
        print("=" * 78)


if __name__ == "__main__":
    main()
