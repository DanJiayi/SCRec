#!/usr/bin/env bash
# Encode user purchase histories and train a user-level RQ-VAE (user Semantic ID).
#
# Usage:
#   bash run_user_sid.sh                    # Beauty, default local encoder
#   bash run_user_sid.sh Sports_and_Outdoors
#   SENT_EMB_MODEL=../sentence-t5-base PCA_DIM=512 MAX_ITEMS=50 MAX_CHARS=2000 bash run_user_sid.sh Beauty
#
# Outputs:
#   cache/AmazonReviews2014/{category}/processed/user_embeddings.json
#   cache/AmazonReviews2014/{category}/processed/user_embeddings.sent_emb
#   cache/AmazonReviews2014/{category}/processed/user_pca_embeddings_{d}d.npy
#   cache/AmazonReviews2014/{category}/codebook/codebook-user.json
#   cache/AmazonReviews2014/{category}/codebook/codebook-user-stats.json
#   ckpt/{category}/rqvae/rqvae-{category}-user.pth

set -euo pipefail

CATEGORY="${1:-Beauty}"
SENT_EMB_MODEL="${SENT_EMB_MODEL:-../sentence-t5-base}"
PCA_DIM="${PCA_DIM:-512}"
MAX_ITEMS="${MAX_ITEMS:-50}"
MAX_CHARS="${MAX_CHARS:-2000}"

cd "$(dirname "$0")"

echo "[1/2] encoding user histories -> ${CATEGORY}"
python3 preprocess/encode_users.py \
    --category "${CATEGORY}" \
    --model-path "${SENT_EMB_MODEL}" \
    --max-items "${MAX_ITEMS}" \
    --max-chars "${MAX_CHARS}" \
    --pca-dim "${PCA_DIM}"

echo "[2/2] training user RQ-VAE -> ${CATEGORY}"
python3 train_rqvae_user_sid.py \
    --config quantization/rqvae_user_config.yaml \
    --category "${CATEGORY}"

echo "[DONE] ${CATEGORY}: user Semantic IDs are in cache/AmazonReviews2014/${CATEGORY}/codebook/"
