This repository contains the code for the paper "Addressing Cross-Stage Decoupling of Semantic and Collaborative Signals in Generative Recommendation".

## 🚀 Quick Start

#### Step 1: Extract Embeddings
Generate embeddings for target and collaborative items:

```bash
python3 -m preprocess.build_prompt --category Beauty
python3 -m preprocess.encode_items --category Beauty
```

Supported categories: `Beauty`, `Sports_and_Outdoors`, `Toys_and_Games`. Replace `Beauty` with your desired dataset.

---

#### Step 2: Train RQ-VAE and Build Code Sequences

Train RQ-VAE and construct discrete code sequences:

```bash
python3 train_rqvae_from_emb.py
```

By default, this uses the Beauty dataset. To switch datasets or modify configurations, edit:
```text
quantization/rqvae_config.yaml
```
and follow the instructions in the inline comments.

---

#### Step 3: Train Generative Model and Evaluate

Run training and evaluation (on three datasets):

```bash
bash run.sh
```


---

## 🧑‍💻 User Semantic ID (optional)

Besides item Semantic IDs, the repo also supports learning **user** Semantic IDs by
quantizing user behaviour embeddings with the same RQ-VAE toolchain. No LLM
distillation is involved: each user's purchase history is flattened into one
sentence of item titles and encoded by a pretrained text encoder.

```bash
# 0) sanity check on the prompts only (no torch / no model needed)
python3 preprocess/encode_users.py --category Beauty --dry-run

# 1) + 2) encode histories and train the user RQ-VAE
bash run_user_sid.sh Beauty
# or step by step
python3 preprocess/encode_users.py --category Beauty \
    --model-path ../sentence-t5-base --max-items 50 --max-chars 2000 --pca-dim 512
python3 train_rqvae_user_sid.py --category Beauty \
    --config quantization/rqvae_user_config.yaml
```

Encoding can also go through any **OpenAI-compatible embeddings API** instead of a
local model (no model download, resumes from a checkpoint after network breaks;
already-encoded users are never re-billed):

```bash
OPENAI_API_KEY=sk-xxx OPENAI_BASE_URL=https://api.openai.com/v1 \
python3 preprocess/encode_users.py --category Beauty \
    --api-model text-embedding-3-large --pca-dim 512
# or via the launcher
API_MODEL=text-embedding-3-large bash run_user_sid.sh Beauty
```

API checkpoints live under
`processed/api_checkpoints/{model}/` (`meta.json` + `rows.f32` + `index.jsonl`);
delete that directory only when switching embedding models, otherwise the run
resumes automatically. All users of one category must be encoded with the
**same** model - mixing models corrupts the matrix.

Generated artifacts (per category):

| File | Content |
| --- | --- |
| `processed/user_embeddings.json` | `{user_asin: [[vector]]}`, `emb_index=0`, easiest to consume |
| `processed/user_embeddings.sent_emb` | float32 matrix, row `i` == user id `i` from `id_mapping.json`, row 0 is the zero `[PAD]` row |
| `processed/user_pca_embeddings_{d}d.npy` | PCA-reduced matrix, same row order |
| `processed/user_embeddings_meta.json` | model / dims / encoded & missing users |
| `codebook/codebook-user.json` | `{user_asin: [c1, ..., cL]}` user Semantic IDs |
| `codebook/codebook-user-stats.json` | collision rate, per-depth codebook utilisation / entropy |
| `ckpt/{category}/rqvae/rqvae-{category}-user.pth` | RQ-VAE weights |

Hyper-parameters live in `quantization/rqvae_user_config.yaml`. Users have far fewer
behaviour patterns than items, so `num_layers` defaults to 8 (item SIDs use
16/32); check `codebook-user-stats.json` – a low `codebook_utilisation` together
with a high `max_prefix_share` means the user embedding manifold is collapsing
and the prompt/encoder should be revised.

---

## 🔧 Plug-and-play Module

We also implement our proposed framework as a light-weight plug-and-play module and evaluate its performance on both TIGER[1] and LIGER[2]. You can reproduce the plug-and-play experiments in the `csa-plug-and-play` directory by following the instructions in:

```
csa-plug-and-play/readme.md
```

This experiment is built upon the official open-source codebase of [LIGER](https://github.com/facebookresearch/liger) (including code for TIGER and LIGER)

Our wrapped module is located at:

```
csa-plug-and-play/src/csa_module
```

---
### Acknowledgement

For the generative stage in the main experiments, we use the basic environment and code from [RPG](https://github.com/facebookresearch/RPG_KDD2025) (e.g., the dataloader, evaluation, basic pipeline and trainer).

For extracting basic item textual information and similar items, we use the processed data from [GRAM](https://github.com/skleee/GRAM).


---

### References
[1] Shashank Rajput, Nikhil Mehta, Anima Singh, Raghunandan Hulikal Keshavan, Trung Vu, Lukasz Heldt, Lichan Hong, Yi Tay, Vinh Tran, Jonah Samost, et al. 2023. Recommender systems with generative retrieval. Advances in Neural Information Processing Systems 36 (2023), 10299–10315.

[2] Guanyu Lin, Zhigang Hua, Tao Feng, Shuang Yang, Bo Long, and Jiaxuan You. 2025. Unified semantic and ID representation learning for deep recommenders. arXiv preprint arXiv:2502.16474 (2025).
