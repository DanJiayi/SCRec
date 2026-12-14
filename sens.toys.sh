#!/usr/bin/env bash
# ============================================================================
# Hyper-parameter sensitivity study (coordinate sweep) for Toys_and_Games
# ============================================================================
# One parameter at a time; all the others stay at the `full` ablation config:
#   --model=CSA --category=Toys_and_Games --lr=0.01 --temperature=0.03
#   --n_codebook=16 --code_weight_tau=2.0
#   --adapter_rank=2 --adapter_alpha=2    (scale = alpha/rank = 1.0)
#   --crowd_bal_weight=0.5 --crowd_info_weight=0.5 --crowd_orth_weight=0.5
#   --mlora_last_layer_only=true
#   --user_sid_level_emb=true --user_sid_level_scale=false
#   --user_group_token_num=3
#
# Sweeps (4 + 4 + 5 + 4 = 17 runs, NOT a factorial grid):
#   adapter_rank           : 2 4 8 16             (base 2)
#   adapter_alpha          : 2 4 8 16             (base 2)
#   crowd_*_weight (equal) : 0.01 0.05 0.1 0.5 1  (base 0.5)
#   lr                     : 1e-4 1e-3 1e-2 0.1   (base 0.01)
#
# NOTE: with the base values above, 4 runs are byte-identical
# (rank_2 / w_0.5 / lr_1e-2 / alpha_2): their spread is a free run-to-run noise estimate, see the
# noise-check section of the summary.
# (adapter_alpha has no base point in its sweep: base 2 is not in 2 4 8 16,
#  so all 4 alpha runs are new - that is why the count is 17 and not 16.)
#
# Results go to a dedicated file/dir (the tag namespace differs from the older
# sens.sports.sh sweep, whose rows used independent bal/info/orth weights):
#   ${result_file} / ${log_dir}
#
# Usage:
#   bash sens.toys.sh                          # all 17 runs
#   GPU_ID=1 bash sens.toys.sh                 # pick the GPU
#   PYTHON_BIN=python3 bash sens.toys.sh       # host without `python` on PATH
#   EXTRA_ARGS="--cache_dir=/data/cache" bash sens.toys.sh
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

category="Toys_and_Games"

# ── Base configuration (= `full` in ablation_toys.sh) ────────────────────
BASE_RANK=2
BASE_ALPHA=2
BASE_W=0.5
BASE_LR=0.01

# Flags shared by every run (only the 4 swept values vary)
base_common="--model=CSA \
--category=${category} \
--temperature=0.03 \
--n_codebook=16 \
--code_weight_tau=2.0 \
--mlora_last_layer_only=true \
--user_sid_level_emb=true \
--user_sid_level_scale=false \
--user_group_token_num=3"

SWEEP_TAG="${SWEEP_TAG:-c17}"
log_dir="${LOG_DIR:-logs_sens_${SWEEP_TAG}/${category}}"
result_file="${RESULT_FILE:-sens_results_${category}_${SWEEP_TAG}.txt}"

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

# ── The four coordinate sweeps ─────────────────────────────────────────────
base_w="--crowd_bal_weight=${BASE_W} \
--crowd_info_weight=${BASE_W} \
--crowd_orth_weight=${BASE_W}"
base_lr="--lr=${BASE_LR}"
base_adapter="--adapter_rank=${BASE_RANK} --adapter_alpha=${BASE_ALPHA}"

# 1) adapter_rank (alpha / weights / lr at base)
for v in 2 4 8 16; do
  run_one "rank_${v}" "adapter_rank=${v} (base ${BASE_RANK})" \
    "${base_common} ${base_lr} --adapter_rank=${v} --adapter_alpha=${BASE_ALPHA} ${base_w}"
done

# 2) adapter_alpha (rank / weights / lr at base)
for v in 2 4 8 16; do
  run_one "alpha_${v}" "adapter_alpha=${v} (base ${BASE_ALPHA})" \
    "${base_common} ${base_lr} --adapter_rank=${BASE_RANK} --adapter_alpha=${v} ${base_w}"
done

# 3) crowd_bal/info/orth_weight - all three EQUAL (rank / alpha / lr at base)
for v in 0.01 0.05 0.1 0.5 1; do
  run_one "w_${v}" "crowd_bal/info/orth_weight=${v} (base ${BASE_W})" \
    "${base_common} ${base_lr} ${base_adapter} \
--crowd_bal_weight=${v} \
--crowd_info_weight=${v} \
--crowd_orth_weight=${v}"
done

# 4) lr (rank / alpha / weights at base)
for v in 1e-4 1e-3 1e-2 0.1; do
  run_one "lr_${v}" "lr=${v} (base ${BASE_LR})" \
    "${base_common} --lr=${v} ${base_adapter} ${base_w}"
done

# ── Summary ───────────────────────────────────────────────────────────────
echo ""
echo "==== Sensitivity summary, one row per run (sorted by run order) ===="
if grep -q "Test Results" "$result_file" 2>/dev/null; then
  base_ndcg=$(sed -n 's/^sens=rank_2 .*ndcg@10.: \([0-9.]*\).*/\1/p' "$result_file" | head -n 1)
  printf '%-6s %-8s %12s %12s %14s\n' "param" "value" "ndcg@10" "recall@10" "delta_vs_base"
  awk -v base="${base_ndcg:-}" '
    match($0, /^sens=(rank|alpha|w|lr)_([^ |]+)/) {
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
  echo "(base = rank_2 row, ndcg@10 = ${base_ndcg:-missing}; delta on the 4"
  echo " identical base points rank_2 / w_0.5 / lr_1e-2 / alpha_2 is pure noise)"
else
  echo "(no Test Results recorded yet in ${result_file})"
fi

# ── Noise check: the base-config runs share one command ───────────────────
echo ""
echo "==== Run-to-run noise check (identical base-config commands) ===="
base_rows=$(sed -n 's/^\(sens=rank_2 \).*ndcg@10.: \([0-9.]*\).*/\1 -> \2/p; s/^\(sens=w_0.5 \).*ndcg@10.: \([0-9.]*\).*/\1 -> \2/p; s/^\(sens=lr_1e-2 \).*ndcg@10.: \([0-9.]*\).*/\1 -> \2/p; s/^\(sens=alpha_2 \).*ndcg@10.: \([0-9.]*\).*/\1 -> \2/p' "$result_file" 2>/dev/null)
if [[ -n "${base_rows}" ]]; then
  echo "$base_rows"
  echo "spread (max-min) of the above = the noise band for every delta above;"
  echo "deltas smaller than this spread are not real effects."
else
  echo "(base-point rows not complete yet)"
fi

echo ""
echo "Done. Logs in ${log_dir}/, results in ${result_file}"
