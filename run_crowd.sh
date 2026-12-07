#!/usr/bin/env bash
# Crowd soft-clustering (v5) ablation on/off comparison.
# The flag defaults to true in genrec/models/CSA/config.yaml, so the "on" runs
# below are explicit only for readability.

set -e

export CUDA_VISIBLE_DEVICES=0

# ── ON: 128 prototypes, d_crowd=128, three auxiliary losses + last-layer gate
python main.py \
    --model=CSA \
    --category=Beauty \
    --lr=0.01 \
    --temperature=0.03 \
    --n_codebook=32 \
    --use_crowd_cluster=true \
    --n_crowd_protos=128 \
    --d_crowd=128 \
    --crowd_bal_weight=0.01 \
    --crowd_orth_weight=0.1 \
    --crowd_info_weight=0.03

# ── OFF: reproduces the pre-change behaviour bit for bit
python main.py \
    --model=CSA \
    --category=Beauty \
    --lr=0.01 \
    --temperature=0.03 \
    --n_codebook=32 \
    --use_crowd_cluster=false
