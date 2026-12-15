#!/usr/bin/env bash
# ============================================================================
# Regularisation-weight scan: Sports_and_Outdoors
# ============================================================================
# MLoRA config is FROZEN; only the crowd-clustering regularisation weight moves.
#
#   adapter_rank          = 4          (fixed)
#   adapter_alpha         = 16         (fixed, effective scale alpha/rank = 4)
#   mlora_last_layer_only = false      (fixed -> adapters on BOTH layers, 917K)
#
# Swept:
#   reg_weight in {0.003, 0.01, 0.03, 0.1, 0.5}
#     One weight drives all three auxiliary crowd losses (marginal-entropy
#     balance + InfoNCE + prototype orthogonality), so this is a 1-D scan.
#     reg_weight=0 is covered by the `no_reg` arm of ablation_sports.sh.
#
# Results go to a NEW file because the old
# grid_test_results_sports_loss_weights.txt holds a 3-D bal/info/orth grid
# that no longer corresponds to any configurable parameter.
#
# Usage
#   bash run_grid_sports_loss_weights.sh                        # all 5
#   GPU_ID=1 bash run_grid_sports_loss_weights.sh               # pick the GPU
#   SHARD_N=2 SHARD_IDX=0 bash run_grid_sports_loss_weights.sh  # shard 0 of 2
#
# Results are APPENDED to $result_file (never truncated); combos that already
# produced a "Test Results" line are skipped on re-run, so this scan is
# resumable. FAILED / NO_TEST_RESULT rows are retried.
#
# NOTE: `set -e` is deliberately NOT used - one failing combo must not abort
# the remaining ones. Failures are recorded and retried on the next invocation.
# ============================================================================
set -uo pipefail

category="Sports_and_Outdoors"
dataset_args="--n_codebook=16 --code_weight_tau=2.0"

# ── Frozen MLoRA placement / capacity ────────────────────────────────────────
rank=4
alpha=16
last_only="false"          # false -> every layer gets MLoRA adapters

# ── Swept values ────────────────────────────────────────────────────────────
REG_VALUES="0.003 0.01 0.03 0.1 0.5"

log_dir="logs_grid/sports_reg_weight/${category}"
result_file="grid_test_results_sports_reg_weight.txt"

# Sharding for multi-GPU: run in parallel with SHARD_IDX=0,1,...,SHARD_N-1
gpu_id="${GPU_ID:-0}"
shard_idx="${SHARD_IDX:-0}"
shard_n="${SHARD_N:-1}"

# Extra flags appended to every run (e.g. ablation arms).
EXTRA_ARGS="${EXTRA_ARGS:-}"

# Python interpreter (override with PYTHON_BIN=python3 if the host
# has no `python` on PATH).
PYTHON_BIN="${PYTHON_BIN:-python}"

total=0
for _ in $REG_VALUES; do total=$((total + 1)); done

mkdir -p "$log_dir"
if [[ ! -f "$result_file" ]]; then
  echo "# reg_weight scan: Sports_and_Outdoors, rank=${rank} alpha=${alpha} last_layer_only=${last_only}" > "$result_file"
fi

idx=0
for reg in $REG_VALUES; do
  idx=$((idx + 1))

  # shard filter
  if (( shard_n > 1 && idx % shard_n != shard_idx )); then
    continue
  fi

  tag="reg${reg}"

  # Resume: only skip a combo that actually produced a Test Results line.
  # FAILED / NO_TEST_RESULT entries are retried.
  if grep -q "^combo=${tag} .*Test Results" "$result_file" 2>/dev/null; then
    echo "[SKIP ${idx}/${total}] ${tag} (already done)"
    continue
  fi

  log_path="${log_dir}/${tag}.log"
  mkdir -p "$(dirname "$log_path")"   # self-heal if the dir vanished
  echo "[RUN  ${idx}/${total}] ${tag}  (gpu ${gpu_id})"

  if CUDA_VISIBLE_DEVICES="${gpu_id}" "${PYTHON_BIN}" main.py \
      --model=CSA \
      --category="${category}" \
      --lr=0.01 \
      --temperature=0.03 \
      ${dataset_args} \
      --adapter_rank="${rank}" \
      --adapter_alpha="${alpha}" \
      --reg_weight="${reg}" \
      --mlora_last_layer_only="${last_only}" \
      ${EXTRA_ARGS} \
      2>&1 | tee "$log_path"; then
    test_line=$(grep "Test Results:" "$log_path" | grep -v "Periodic" | tail -n 1 || true)
    if [[ -n "$test_line" ]]; then
      echo "combo=${tag} | rank=${rank} alpha=${alpha} last_layer_only=${last_only} reg=${reg} | ${test_line}" >> "$result_file"
    else
      echo "combo=${tag} | rank=${rank} alpha=${alpha} last_layer_only=${last_only} reg=${reg} | NO_TEST_RESULT (see ${log_path})" >> "$result_file"
    fi
  else
    echo "combo=${tag} | rank=${rank} alpha=${alpha} last_layer_only=${last_only} reg=${reg} | FAILED (see ${log_path})" >> "$result_file"
  fi
done

# ── Summary ─────────────────────────────────────────────────────────────────
# rank_rows: result rows on stdin -> "ndcg \t row", sorted best-first.
rank_rows() {
  awk 'match($0, /ndcg@10.: [0-9.]+/) {
         v = substr($0, RSTART, RLENGTH); sub(/.*: /, "", v);
         printf "%.6f\t%s\n", v, $0
       }' | sort -rn
}

echo ""
echo "==== ${category}: all ${total} combos by ndcg@10 (shard ${shard_idx}/${shard_n}) ===="
if grep -q "Test Results" "$result_file"; then
  rank_rows < "$result_file" | cut -f2-
else
  echo "(no Test Results recorded yet in ${result_file})"
fi

echo ""
echo "==== ${category}: ndcg@10 per reg_weight ===="
awk -v vals="${REG_VALUES}" '
  /^combo=/ {
    if (!match($0, / reg=[0-9.]+ /)) next
    r = substr($0, RSTART + 5, RLENGTH - 7)
    if (!match($0, /ndcg@10.: [0-9.]+/)) next
    v = substr($0, RSTART, RLENGTH); sub(/.*: /, "", v)
    s[r] += v; c[r]++
  }
  END {
    if (!length(c)) { print "(no data yet)"; exit }
    printf "%-14s %s\n", "reg_weight", "ndcg@10"
    n = split(vals, V, " ")
    for (j = 1; j <= n; j++) {
      k = V[j]
      printf "%-14s %s\n", k, (c[k] ? sprintf("%.4f (n=%d)", s[k]/c[k], c[k]) : "n/a")
    }
  }
' "$result_file"

echo ""
echo "Done. Logs in ${log_dir}, results appended to ${result_file}"
