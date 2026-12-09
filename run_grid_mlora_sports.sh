#!/usr/bin/env bash
# ============================================================================
# Grid search: MLoRA placement (last layer vs all layers)  x  (rank, alpha)
# ============================================================================
# The three crowd-clustering weights are FROZEN at the best values found by the
# previous crowd_mlora sweep for this dataset:
#
#   crowd_bal_weight  = 0.003
#   crowd_info_weight = 0.03
#   crowd_orth_weight = 0.01
#
# Swept dimensions (same rank/alpha ranges as the previous run_grid):
#   mlora_last_layer_only in {true, false}       (ll = last layer, all = all layers)
#   adapter_rank          in {4, 8, 16}
#   adapter_alpha         in {2*rank, 4*rank}    (effective scale alpha/rank in {2,4})
#
#   3 ranks x 2 alpha-multipliers x 2 placements = 12 combinations
#
# Reference run (previous sweep's best, last layer only):
#   CUDA_VISIBLE_DEVICES=0 python main.py --model=CSA --category=Sports_and_Outdoors \
#     --lr=0.01 --temperature=0.03 --n_codebook=16 --code_weight_tau=2.0 \
#     --adapter_rank=8 --adapter_alpha=32 \
#     --crowd_bal_weight=0.01 --crowd_info_weight=0.03 --crowd_orth_weight=0.1 \
#     --mlora_last_layer_only=true
#
# Usage
#   bash run_grid_mlora_sports.sh                        # single GPU, all 12
#   GPU_ID=1 bash run_grid_mlora_sports.sh               # pick the GPU
#   SHARD_N=2 SHARD_IDX=0 bash run_grid_mlora_sports.sh  # shard 0 of 2 (parallel)
#
# Results are APPENDED to $result_file (never truncated); combos that already
# produced a "Test Results" line are skipped on re-run, so the sweep is
# resumable after an interruption.
#
# NOTE: `set -e` is deliberately NOT used - one failing combo must not abort
# the remaining 11. Failures are recorded and retried on the next invocation.
# ============================================================================
set -uo pipefail

category="Sports_and_Outdoors"
dataset_args="--n_codebook=16 --code_weight_tau=2.0"

# ── Frozen crowd-clustering weights (best values from the previous sweep) ─────
bal="0.01"
info="0.03"
orth="0.1"

log_dir="logs_grid/mlora_placement/${category}"
result_file="grid_test_results_mlora_placement_${category}.txt"

# Sharding for multi-GPU: run in parallel with SHARD_IDX=0,1,...,SHARD_N-1
gpu_id="${GPU_ID:-0}"
shard_idx="${SHARD_IDX:-0}"
shard_n="${SHARD_N:-1}"

# Extra flags appended to every run (e.g. ablation arms).
EXTRA_ARGS="${EXTRA_ARGS:-}"

# Python interpreter (override with PYTHON_BIN=python3 if the host
# has no `python` on PATH).
PYTHON_BIN="${PYTHON_BIN:-python}"

total=12

mkdir -p "$log_dir"
if [[ ! -f "$result_file" ]]; then
  echo "# Grid results: MLoRA placement x (rank,alpha), crowd weights frozen, category=${category}" > "$result_file"
fi

idx=0
for rank in 4 8 16; do
  for mult in 2 4; do
    alpha=$((rank * mult))
    for last_only in true false; do
      idx=$((idx + 1))

      # shard filter
      if (( shard_n > 1 && idx % shard_n != shard_idx )); then
        continue
      fi

      if [[ "$last_only" == "true" ]]; then layer_tag="ll"; else layer_tag="all"; fi
      tag="r${rank}_a${alpha}_${layer_tag}"

      # Resume: only skip a combo that actually produced a Test Results line.
      # FAILED / NO_TEST_RESULT entries are retried.
      if grep -q "^combo=${tag} .*Test Results" "$result_file" 2>/dev/null; then
        echo "[SKIP ${idx}/${total}] ${tag} (already done)"
        continue
      fi

      log_path="${log_dir}/${tag}.log"
      echo "[RUN  ${idx}/${total}] ${tag}  (gpu ${gpu_id}, mlora_last_layer_only=${last_only})"

      if CUDA_VISIBLE_DEVICES="${gpu_id}" "${PYTHON_BIN}" main.py \
          --model=CSA \
          --category="${category}" \
          --lr=0.01 \
          --temperature=0.03 \
          ${dataset_args} \
          --adapter_rank="${rank}" \
          --adapter_alpha="${alpha}" \
          --crowd_bal_weight="${bal}" \
          --crowd_info_weight="${info}" \
          --crowd_orth_weight="${orth}" \
          --mlora_last_layer_only="${last_only}" \
          ${EXTRA_ARGS} \
          2>&1 | tee "$log_path"; then
        test_line=$(grep "Test Results:" "$log_path" | grep -v "Periodic" | tail -n 1 || true)
        if [[ -n "$test_line" ]]; then
          echo "combo=${tag} | rank=${rank} alpha=${alpha} last_layer_only=${last_only} | ${test_line}" >> "$result_file"
        else
          echo "combo=${tag} | rank=${rank} alpha=${alpha} last_layer_only=${last_only} | NO_TEST_RESULT (see ${log_path})" >> "$result_file"
        fi
      else
        echo "combo=${tag} | rank=${rank} alpha=${alpha} last_layer_only=${last_only} | FAILED (see ${log_path})" >> "$result_file"
      fi
    done
  done
done

# ── Summary ─────────────────────────────────────────────────────────────────
# rank_rows: result rows on stdin -> "ndcg \t row", sorted best-first.
rank_rows() {
  awk 'match($0, /ndcg@10.: [0-9.]+/) {
         v = substr($0, RSTART, RLENGTH); sub(/.*: /, "", v);
         printf "%.6f\t%s\n", v, $0
       }' | sort -rn
}

# Fixed (rank,alpha) order for the head-to-head table.
PAIRS="r4_a8 r4_a16 r8_a16 r8_a32 r16_a32 r16_a64"

echo ""
echo "==== ${category}: top-10 by ndcg@10, all 12 combos (shard ${shard_idx}/${shard_n}) ===="
if grep -q "Test Results" "$result_file"; then
  rank_rows < "$result_file" | cut -f2- | head -n 10
else
  echo "(no Test Results recorded yet in ${result_file})"
fi

echo ""
echo "==== ${category}: last-layer vs all-layers   (delta = ll - all) ===="
awk -v pairs="${PAIRS}" '
  BEGIN { n = split(pairs, P, " "); found = 0 }
  /^combo=/ {
    p = index($0, " | "); if (p == 0) next
    tag = substr($0, 7, p - 7)              # e.g. r4_a8_ll  /  r4_a8_all
    if (match($0, /ndcg@10.: [0-9.]+/)) {
      v = substr($0, RSTART, RLENGTH); sub(/.*: /, "", v)
      if (tag ~ /_ll$/)  { llv[substr(tag, 1, length(tag) - 3)]  = v; found = 1 }
      if (tag ~ /_all$/) { allv[substr(tag, 1, length(tag) - 4)] = v; found = 1 }
    }
  }
  END {
    if (!found) { print "(no data yet)"; exit }
    printf "%-10s %12s %12s %12s\n", "rank_alpha", "last_layer", "all_layers", "delta"
    for (i = 1; i <= n; i++) {
      k = P[i]
      a = (k in llv)  ? sprintf("%.4f",  llv[k])                 : "-"
      b = (k in allv) ? sprintf("%.4f",  allv[k])                : "-"
      d = (k in llv && k in allv) ? sprintf("%+.4f", llv[k] - allv[k]) : "-"
      printf "%-10s %12s %12s %12s\n", k, a, b, d
    }
  }
' "$result_file"

echo ""
echo "Done. Logs in ${log_dir}, results appended to ${result_file}"
