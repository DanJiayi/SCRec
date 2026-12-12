#!/usr/bin/env bash
# ============================================================================
# Hyper-parameter sensitivity study (coordinate sweep) for Sports_and_Outdoors
# ============================================================================
# One parameter at a time; all the others stay at the base configuration:
#   --model=CSA --category=Sports_and_Outdoors --lr=0.01 --temperature=0.03
#   --n_codebook=16 --code_weight_tau=2.0
#   --adapter_rank=2 --adapter_alpha=8
#   --crowd_bal_weight=0.01 --crowd_info_weight=0.1 --crowd_orth_weight=0.1
#   --mlora_last_layer_only=false
#   --user_sid_level_emb=true --user_sid_level_scale=true
#
# Sweeps (5 sweeps x 4 values = 20 runs, NOT a factorial grid):
#   adapter_rank      : 2 4 8 16       (base 2)
#   crowd_bal_weight  : 0.01 0.1 1 2   (base 0.01)
#   crowd_info_weight : 0.01 0.1 1 2   (base 0.1)
#   crowd_orth_weight : 0.01 0.1 1 2   (base 0.1)
#   lr                : 1e-4 1e-3 1e-2 0.1   (base 0.01)
#
# NOTE: the five base points (rank_2, bal_0.01, info_0.1, orth_0.1, lr_1e-2)
# run the SAME command, so 5 of the 20 runs are identical - their spread is a
# free run-to-run noise estimate (see the noise-check section of the summary).
#
# Usage:
#   bash sens.sports.sh                          # all 20 runs
#   GPU_ID=1 bash sens.sports.sh                 # pick the GPU
#   PYTHON_BIN=python3 bash sens.sports.sh       # host without `python` on PATH
#   EXTRA_ARGS="--cache_dir=/data/cache" bash sens.sports.sh
#
# Resume-safe: a run whose row already contains "Test Results" is skipped, so
# an interrupted invocation can simply be repeated. FAILED / NO_TEST_RESULT
# rows are retried.
#
# NOTE: `set -e` is deliberately NOT used - one failing run must not abort the
# remaining ones. Failures are recorded and retried on the next call.
# ============================================================================
set -uo pipefail

cd "$(dirname "$0")"

category="Sports_and_Outdoors"

# ── Base configuration ─────────────────────────────────────────────────────
BASE_RANK=2
BASE_BAL=0.01
BASE_INFO=0.1
BASE_ORTH=0.1
BASE_LR=0.01

# Flags shared by every run (only the 5 swept values vary)
base_common="--model=CSA \
--category=${category} \
--temperature=0.03 \
--n_codebook=16 \
--code_weight_tau=2.0 \
--adapter_alpha=8 \
--mlora_last_layer_only=false \
--user_sid_level_emb=true \
--user_sid_level_scale=true"

log_dir="logs_sens/${category}"
result_file="sens_results_${category}.txt"

gpu_id="${GPU_ID:-0}"
PYTHON_BIN="${PYTHON_BIN:-python}"
EXTRA_ARGS="${EXTRA_ARGS:-}"

mkdir -p "$log_dir"
if [[ ! -f "$result_file" ]]; then
  echo "# Sensitivity sweep (one parameter at a time), category=${category}" > "$result_file"
fi

# ── One experiment ──────────────────────────────────────────────────────────
# run_one <tag> <note> <full args>
run_one() {
  local tag="$1"
  local note="$2"
  local args="$3"

  # Resume: only skip a run that actually produced a Test Results line.
  if grep -q "^sens=${tag} .*Test Results" "$result_file" 2>/dev/null; then
    echo "[SKIP] ${tag} (already done)"
    return 0
  fi

  local log_path="${log_dir}/${tag}.log"
  mkdir -p "$(dirname "$log_path")"   # self-heal if the dir vanished mid-run
  echo "[RUN ] ${tag}  (gpu ${gpu_id})"

  if CUDA_VISIBLE_DEVICES="${gpu_id}" "${PYTHON_BIN}" main.py \
      ${args} \
      ${EXTRA_ARGS} \
      2>&1 | tee "$log_path"; then
    # `grep -v Periodic` drops the per-interval lines; the last one left is the
    # final test evaluation, which is what the grid scripts record too.
    local test_line
    test_line=$(grep "Test Results:" "$log_path" | grep -v "Periodic" | tail -n 1 || true)
    if [[ -n "$test_line" ]]; then
      echo "sens=${tag} | ${note} | ${test_line}" >> "$result_file"
    else
      echo "sens=${tag} | ${note} | NO_TEST_RESULT (see ${log_path})" >> "$result_file"
    fi
  else
    echo "sens=${tag} | ${note} | FAILED (see ${log_path})" >> "$result_file"
  fi
}

# ── The five coordinate sweeps ──────────────────────────────────────────────
base_weights="--crowd_bal_weight=${BASE_BAL} \
--crowd_info_weight=${BASE_INFO} \
--crowd_orth_weight=${BASE_ORTH}"
base_lr="--lr=${BASE_LR}"

# 1) adapter_rank (weights + lr at base)
for v in 2 4 8 16; do
  run_one "rank_${v}" "adapter_rank=${v} (base ${BASE_RANK})" \
    "${base_common} ${base_lr} --adapter_rank=${v} ${base_weights}"
done

# 2) crowd_bal_weight (rank + other weights + lr at base)
for v in 0.01 0.1 1 2; do
  run_one "bal_${v}" "crowd_bal_weight=${v} (base ${BASE_BAL})" \
    "${base_common} ${base_lr} --adapter_rank=${BASE_RANK} \
--crowd_bal_weight=${v} \
--crowd_info_weight=${BASE_INFO} \
--crowd_orth_weight=${BASE_ORTH}"
done

# 3) crowd_info_weight (rank + other weights + lr at base)
for v in 0.01 0.1 1 2; do
  run_one "info_${v}" "crowd_info_weight=${v} (base ${BASE_INFO})" \
    "${base_common} ${base_lr} --adapter_rank=${BASE_RANK} \
--crowd_bal_weight=${BASE_BAL} \
--crowd_info_weight=${v} \
--crowd_orth_weight=${BASE_ORTH}"
done

# 4) crowd_orth_weight (rank + other weights + lr at base)
for v in 0.01 0.1 1 2; do
  run_one "orth_${v}" "crowd_orth_weight=${v} (base ${BASE_ORTH})" \
    "${base_common} ${base_lr} --adapter_rank=${BASE_RANK} \
--crowd_bal_weight=${BASE_BAL} \
--crowd_info_weight=${BASE_INFO} \
--crowd_orth_weight=${v}"
done

# 5) lr (rank + all weights at base)
for v in 1e-4 1e-3 1e-2 0.1; do
  run_one "lr_${v}" "lr=${v} (base ${BASE_LR})" \
    "${base_common} --lr=${v} --adapter_rank=${BASE_RANK} ${base_weights}"
done

# ── Summary ───────────────────────────────────────────────────────────────
echo ""
echo "==== Sensitivity summary, one row per run (sorted by run order) ===="
if grep -q "Test Results" "$result_file" 2>/dev/null; then
  base_ndcg=$(sed -n 's/^sens=rank_2 .*ndcg@10.: \([0-9.]*\).*/\1/p' "$result_file" | head -n 1)
  printf '%-6s %-8s %12s %12s %14s\n' "param" "value" "ndcg@10" "recall@10" "delta_vs_base"
  awk -v base="${base_ndcg:-}" '
    match($0, /^sens=(rank|bal|info|orth|lr)_([^ |]+)/) {
      tag = substr($0, RSTART + 5, RLENGTH - 5);
      split(tag, a, "_"); p = a[1]; v = a[2];
      n = "-"; r = "-"; d = "-";
      if (match($0, /ndcg@10.: [0-9.]+/)) {
        n = substr($0, RSTART, RLENGTH); sub(/.*: /, "", n);
        if (base != "") d = sprintf("%+.6f", n - base);
      }
      if (match($0, /recall@10.: [0-9.]+/)) {
        r = substr($0, RSTART, RLENGTH); sub(/.*: /, "", r);
      }
      printf "%-6s %-8s %12s %12s %14s\n", p, v, n, r, d;
    }' "$result_file"
  echo ""
  echo "(base = rank_2 row, ndcg@10 = ${base_ndcg:-missing}; delta on the five"
  echo " base points rank_2 / bal_0.01 / info_0.1 / orth_0.1 / lr_1e-2 is pure noise)"
else
  echo "(no Test Results recorded yet in ${result_file})"
fi

# ── Noise check: the four base-point runs share one command ───────────────
echo ""
echo "==== Run-to-run noise check (identical base-config commands) ===="
base_rows=$(sed -n 's/^\(sens=rank_2 \).*ndcg@10.: \([0-9.]*\).*/\1 -> \2/p; s/^\(sens=bal_0.01 \).*ndcg@10.: \([0-9.]*\).*/\1 -> \2/p; s/^\(sens=info_0.1 \).*ndcg@10.: \([0-9.]*\).*/\1 -> \2/p; s/^\(sens=orth_0.1 \).*ndcg@10.: \([0-9.]*\).*/\1 -> \2/p; s/^\(sens=lr_1e-2 \).*ndcg@10.: \([0-9.]*\).*/\1 -> \2/p' "$result_file" 2>/dev/null)
if [[ -n "${base_rows}" ]]; then
  echo "$base_rows"
  echo "spread (max-min) of the above = the noise band for every delta above;"
  echo "deltas smaller than this spread are not real effects."
else
  echo "(base-point rows not complete yet)"
fi

echo ""
echo "Done. Logs in ${log_dir}/, results in ${result_file}"
