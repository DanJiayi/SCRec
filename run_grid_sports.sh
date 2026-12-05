#!/usr/bin/env bash
set -euo pipefail

# NOTE: --contrastive_alpha / --contrastive_tau / --manifold_beta / --manifold_c
# were removed together with the two alignment losses, so the original grid
# search over those knobs no longer applies. This script now runs a single
# configuration.

category="Sports_and_Outdoors"

log_dir="logs_grid"
result_file="grid_test_results_${category}.txt"

mkdir -p "$log_dir"
if [[ ! -f "$result_file" ]]; then
  echo "# Results (${category})" > "$result_file"
fi

log_path="${log_dir}/cat_${category}.log"
: > "$log_path"

echo "[RUN] category=${category}"

CUDA_VISIBLE_DEVICES=0 python main.py \
  --model=CSA \
  --category=${category} \
  --lr=0.01 \
  --temperature=0.03 \
  --n_codebook=16 \
  --code_weight_tau=2.0 \
  2>&1 | tee "$log_path"

test_line=$(grep "Test Results:" "$log_path" | grep -v "Periodic" | tail -n 1 || true)
if [[ -n "$test_line" ]]; then
  echo "category=${category} | ${test_line}" >> "$result_file"
else
  echo "category=${category} | Test Results: NOT FOUND" >> "$result_file"
fi

echo "Done. Logs in ${log_dir}, results in ${result_file}"
