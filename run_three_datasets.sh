#!/usr/bin/env bash
# ============================================================================
# One-shot launcher: Beauty + Sports_and_Outdoors + Toys_and_Games in one go
# ============================================================================
# Runs the three datasets SEQUENTIALLY in a single invocation (each one fully
# finishes, and its process exits, before the next starts - so VRAM from run i
# is released before run i+1 allocates) and records every run into ONE shared
# result table. Each dataset runs its `full` configuration once - no ablation
# variants here (those live in ablation_beauty.sh / ablation_sports.sh /
# ablation_toys.sh, which use the same hyper-parameters).
#
# Pinned hyper-parameters (per dataset):
#
#   dataset              n_codebook  tau   rank  alpha  bal    info   orth   last_layer_only
#   Beauty                    32     -      2      8   0.003   0.1    0.1    true
#   Sports_and_Outdoors       16    2.0     2      8   0.003   0.1    0.1    false
#   Toys_and_Games            16    2.0     4      8   0.1     0.03   0.1    true
#
# Everything else (--model=CSA --lr=0.01 --temperature=0.03) matches the
# ablation scripts, so the numbers are directly comparable.
#
# Usage:
#   bash run_three_datasets.sh                          # 3 runs, one per dataset
#   GPU_ID=1 bash run_three_datasets.sh                 # pick the GPU
#   PYTHON_BIN=python3 bash run_three_datasets.sh       # no `python` on PATH
#   ONLY=Beauty,Toys_and_Games bash run_three_datasets.sh   # subset
#   EXTRA_ARGS="--cache_dir=/data/cache" bash run_three_datasets.sh
#
# Resume-safe: a run whose row already contains "Test Results" is skipped, so
# an interrupted invocation can simply be repeated. FAILED / NO_TEST_RESULT
# rows are retried.
#
# NOTE: `set -e` is deliberately NOT used - one failing run must not abort the
# remaining datasets. Failures are recorded and retried on the next call.
# ============================================================================
set -uo pipefail

cd "$(dirname "$0")"

# ── The three datasets ─────────────────────────────────────────────────────
# category | n_codebook | code_weight_tau ("" = flag omitted) | adapter_rank |
# adapter_alpha | crowd_bal_weight | crowd_info_weight | crowd_orth_weight |
# mlora_last_layer_only
datasets=(
  "Beauty|32||2|8|0.003|0.1|0.1|true"
  "Sports_and_Outdoors|16|2.0|2|8|0.003|0.1|0.1|false"
  "Toys_and_Games|16|2.0|4|8|0.1|0.03|0.1|true"
)

log_root="logs_3datasets"
result_file="results_three_datasets.txt"

gpu_id="${GPU_ID:-0}"
PYTHON_BIN="${PYTHON_BIN:-python}"
EXTRA_ARGS="${EXTRA_ARGS:-}"
ONLY="${ONLY:-}"

mkdir -p "$log_root"
if [[ ! -f "$result_file" ]]; then
  echo "# Three-dataset runs, one row per dataset" > "$result_file"
fi

# ── One experiment ──────────────────────────────────────────────────────────
# run_one <category> <base_args> <note>
run_one() {
  local category="$1"
  local base_args="$2"
  local note="$3"

  # Resume: only skip a run that actually produced a Test Results line.
  if grep -q "^run=${category}/full .*Test Results" "$result_file" 2>/dev/null; then
    echo "[SKIP] ${category}/full (already done)"
    return 0
  fi

  local log_path="${log_root}/${category}/full.log"
  mkdir -p "$(dirname "$log_path")"   # self-heal if the dir vanished mid-run
  echo "[RUN ] ${category}/full  (gpu ${gpu_id})"

  if CUDA_VISIBLE_DEVICES="${gpu_id}" "${PYTHON_BIN}" main.py \
      ${base_args} \
      ${EXTRA_ARGS} \
      2>&1 | tee "$log_path"; then
    # `grep -v Periodic` drops the per-interval lines; the last one left is the
    # final test evaluation, which is what the grid scripts record too.
    local test_line
    test_line=$(grep "Test Results:" "$log_path" | grep -v "Periodic" | tail -n 1 || true)
    if [[ -n "$test_line" ]]; then
      echo "run=${category}/full | ${note} | ${test_line}" >> "$result_file"
    else
      echo "run=${category}/full | ${note} | NO_TEST_RESULT (see ${log_path})" >> "$result_file"
    fi
  else
    echo "run=${category}/full | ${note} | FAILED (see ${log_path})" >> "$result_file"
  fi
}

# ── The sweep over datasets ────────────────────────────────────────────────
for record in "${datasets[@]}"; do
  IFS='|' read -r category n_codebook code_tau rank alpha bal info orth last_only <<< "$record"

  # ONLY=Beauty,Toys_and_Games → run a subset
  if [[ -n "${ONLY}" && ",${ONLY}," != *",${category},"* ]]; then
    echo "[SKIP] ${category} (not in ONLY=${ONLY})"
    continue
  fi

  base_args="--model=CSA \
--category=${category} \
--lr=0.01 \
--temperature=0.03 \
--n_codebook=${n_codebook} \
--adapter_rank=${rank} \
--adapter_alpha=${alpha} \
--crowd_bal_weight=${bal} \
--crowd_info_weight=${info} \
--crowd_orth_weight=${orth} \
--mlora_last_layer_only=${last_only}"
  [[ -n "${code_tau}" ]] && base_args="${base_args} --code_weight_tau=${code_tau}"

  note="rank=${rank} alpha=${alpha} bal=${bal} info=${info} orth=${orth} last_layer_only=${last_only}"
  echo ""
  echo "############ ${category}  (n_codebook=${n_codebook}${code_tau:+, tau=${code_tau}}) ############"

  run_one "${category}" "${base_args}" "${note}"
done

# ── Summary ───────────────────────────────────────────────────────────────
echo ""
echo "==== Three datasets (ndcg@10 / recall@10) ===="
if grep -q "Test Results" "$result_file" 2>/dev/null; then
  printf '%-22s %12s %12s\n' "dataset" "ndcg@10" "recall@10"
  awk 'match($0, /^run=[^ ]+/) {
         d = substr($0, RSTART + 4, RLENGTH - 4);
         sub(/\/full$/, "", d);
         n = "-"; r = "-";
         if (match($0, /ndcg@10.: [0-9.]+/)) {
           n = substr($0, RSTART, RLENGTH); sub(/.*: /, "", n);
         }
         if (match($0, /recall@10.: [0-9.]+/)) {
           r = substr($0, RSTART, RLENGTH); sub(/.*: /, "", r);
         }
         printf "%-22s %12s %12s\n", d, n, r;
       }' "$result_file" | sort -k1,1
else
  echo "(no Test Results recorded yet in ${result_file})"
fi

echo ""
echo "Done. Per-dataset logs in ${log_root}/<category>/full.log, combined table in ${result_file}"
