#!/usr/bin/env bash
# ============================================================================
# User-SID depth sweep: user_group_token_num = 2 then 1 (Toys_and_Games)
# ============================================================================
# Everything except the number of injected SID digits matches the `full` run of
# ablation_toys.sh:
#   --model=CSA --category=Toys_and_Games --lr=0.01 --temperature=0.03
#   --n_codebook=16 --code_weight_tau=2.0
#   --adapter_rank=2 --adapter_alpha=2    (scale = alpha/rank = 1.0)
#   --crowd_bal_weight=0.5 --crowd_info_weight=0.5 --crowd_orth_weight=0.5
#   --mlora_last_layer_only=true
#   --user_sid_level_emb=true --user_sid_level_scale=false
#
# Runs, in order:
#   ngrp_2   first 2 codebook digits  (prefix sizes [32, 64], flat ids 0..95)
#   ngrp_1   first 1 codebook digit   (prefix size  [32],     flat ids 0..31)
#
# NOTE: with user_group_token_num=1 only digit 0 exists, so the 2048-group
# mean token cannot be located (its id needs digits 0 AND 1) and is skipped
# automatically by _get_group_vector(); --use_group_vec_global stays true but
# becomes a no-op for that run.
#
# Results go to a NEW file/dir (different tag namespace from the ablation
# sweeps, which live in ablation_results_*):
#   ${result_file} / ${log_dir}
#
# Usage:
#   bash ngroup.toys.sh                     # both runs
#   GPU_ID=1 bash ngroup.toys.sh            # pick the GPU
#   PYTHON_BIN=python3 bash ngroup.toys.sh  # host without `python` on PATH
#   EXTRA_ARGS="--cache_dir=/data/cache" bash ngroup.toys.sh
#
# Resume-safe: a run whose row already contains "Test Results" is skipped.
# FAILED / NO_TEST_RESULT rows are retried.
#
# NOTE: `set -e` is deliberately NOT used - one failing run must not abort the
# other one. Failures are recorded and retried on the next call.
# ============================================================================
set -uo pipefail

cd "$(dirname "$0")"

category="Toys_and_Games"

# Same pinned hyper-parameters as the `full` ablation run.
base_args="--model=CSA \
--category=${category} \
--lr=0.01 \
--temperature=0.03 \
--n_codebook=16 \
--code_weight_tau=2.0 \
--adapter_rank=2 \
--adapter_alpha=2 \
--crowd_bal_weight=0.5 \
--crowd_info_weight=0.5 \
--crowd_orth_weight=0.5 \
--mlora_last_layer_only=true \
--user_sid_level_emb=true \
--user_sid_level_scale=false"

log_dir="logs_ngroup/${category}"
result_file="ngroup_results_${category}.txt"

gpu_id="${GPU_ID:-0}"
PYTHON_BIN="${PYTHON_BIN:-python}"
EXTRA_ARGS="${EXTRA_ARGS:-}"

mkdir -p "$log_dir"
if [[ ! -f "$result_file" ]]; then
  echo "# User-SID depth sweep (user_group_token_num), category=${category}" > "$result_file"
fi

# ── One experiment ──────────────────────────────────────────────────────────
# run_one <tag> <note> [extra flags...]
run_one() {
  local tag="$1"
  local note="$2"
  shift 2
  local extra="$*"

  # Resume: only skip a run that actually produced a Test Results line.
  if grep -q "^ngroup=${tag} .*Test Results" "$result_file" 2>/dev/null; then
    echo "[SKIP] ${tag} (already done)"
    return 0
  fi

  local log_path="${log_dir}/${tag}.log"
  mkdir -p "$(dirname "$log_path")"   # self-heal if the dir vanished mid-run
  echo "[RUN ] ${tag}  (gpu ${gpu_id})  ${extra}"

  if CUDA_VISIBLE_DEVICES="${gpu_id}" "${PYTHON_BIN}" main.py \
      ${base_args} \
      ${extra} \
      ${EXTRA_ARGS} \
      2>&1 | tee "$log_path"; then
    # `grep -v Periodic` drops the per-interval lines; the last one left is the
    # final test evaluation, which is what the grid scripts record too.
    local test_line
    test_line=$(grep "Test Results:" "$log_path" | grep -v "Periodic" | tail -n 1 || true)
    if [[ -n "$test_line" ]]; then
      echo "ngroup=${tag} | ${note} | ${test_line}" >> "$result_file"
    else
      echo "ngroup=${tag} | ${note} | NO_TEST_RESULT (see ${log_path})" >> "$result_file"
    fi
  else
    echo "ngroup=${tag} | ${note} | FAILED (see ${log_path})" >> "$result_file"
  fi
}

# ── The two runs, in order ────────────────────────────────────────────────
run_one ngrp_2 \
  "user_group_token_num=2 (digits 0-1)" \
  --user_group_token_num=2

run_one ngrp_1 \
  "user_group_token_num=1 (digit 0 only; group-mean token skipped)" \
  --user_group_token_num=1

# ── Summary ───────────────────────────────────────────────────────────────
echo ""
echo "==== ${category}: user_group_token_num sweep, sorted by ndcg@10 ===="
if grep -q "Test Results" "$result_file" 2>/dev/null; then
  printf '%-10s %12s %12s\n' "variant" "ndcg@10" "recall@10"
  awk 'match($0, /^ngroup=(ngrp_[0-9]+) /) {
         v = substr($0, RSTART + 7, RLENGTH - 7);
         n = "-"; r = "-";
         if (match($0, /ndcg@10.: [0-9.]+/)) {
           n = substr($0, RSTART, RLENGTH); sub(/.*: /, "", n);
         }
         if (match($0, /recall@10.: [0-9.]+/)) {
           r = substr($0, RSTART, RLENGTH); sub(/.*: /, "", r);
         }
         printf "%-10s %12s %12s\n", v, n, r;
       }' "$result_file"
else
  echo "(no Test Results recorded yet in ${result_file})"
fi

echo ""
echo "Done. Logs in ${log_dir}, results in ${result_file}"
