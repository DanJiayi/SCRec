#!/usr/bin/env bash
# ============================================================================
# Loss-weight scan: Sports_and_Outdoors
# ============================================================================
# MLoRA config is FROZEN; only the three crowd-clustering loss weights move.
#
#   adapter_rank          = 4          (fixed)
#   adapter_alpha         = 16         (fixed, effective scale alpha/rank = 4)
#   mlora_last_layer_only = false      (fixed -> adapters on BOTH layers, 917K)
#
# Swept (same ranges as run_grid_crowd_*.sh):
#   crowd_bal_weight  in {0.003, 0.01}
#   crowd_info_weight in {0.01, 0.03}
#   crowd_orth_weight in {0.01, 0.1}
#
#   2 x 2 x 2 = 8 combinations
#
# Usage
#   bash run_grid_sports_loss_weights.sh                        # all 8
#   GPU_ID=1 bash run_grid_sports_loss_weights.sh               # pick the GPU
#   SHARD_N=2 SHARD_IDX=0 bash run_grid_sports_loss_weights.sh  # shard 0 of 2
#
# Results are APPENDED to $result_file (never truncated); combos that already
# produced a "Test Results" line are skipped on re-run, so this scan is
# resumable. FAILED / NO_TEST_RESULT rows are retried.
#
# NOTE: `set -e` is deliberately NOT used - one failing combo must not abort
# the remaining 7. Failures are recorded and retried on the next invocation.
# ============================================================================
set -uo pipefail

category="Sports_and_Outdoors"
dataset_args="--n_codebook=16 --code_weight_tau=2.0"

# ── Frozen MLoRA placement / capacity ────────────────────────────────────────
rank=4
alpha=16
last_only="false"          # false -> every layer gets MLoRA adapters

log_dir="logs_grid/sports_loss_weights/${category}"
result_file="grid_test_results_sports_loss_weights.txt"

# Sharding for multi-GPU: run in parallel with SHARD_IDX=0,1,...,SHARD_N-1
gpu_id="${GPU_ID:-0}"
shard_idx="${SHARD_IDX:-0}"
shard_n="${SHARD_N:-1}"

# Extra flags appended to every run (e.g. ablation arms).
EXTRA_ARGS="${EXTRA_ARGS:-}"

# Python interpreter (override with PYTHON_BIN=python3 if the host
# has no `python` on PATH).
PYTHON_BIN="${PYTHON_BIN:-python}"

total=8

mkdir -p "$log_dir"
if [[ ! -f "$result_file" ]]; then
  echo "# Loss-weight scan: Sports_and_Outdoors, rank=${rank} alpha=${alpha} last_layer_only=${last_only}" > "$result_file"
fi

idx=0
for bal in 0.003 0.01; do
  for info in 0.01 0.03; do
    for orth in 0.01 0.1; do
      idx=$((idx + 1))

      # shard filter
      if (( shard_n > 1 && idx % shard_n != shard_idx )); then
        continue
      fi

      tag="b${bal}_i${info}_o${orth}"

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
          --crowd_bal_weight="${bal}" \
          --crowd_info_weight="${info}" \
          --crowd_orth_weight="${orth}" \
          --mlora_last_layer_only="${last_only}" \
          ${EXTRA_ARGS} \
          2>&1 | tee "$log_path"; then
        test_line=$(grep "Test Results:" "$log_path" | grep -v "Periodic" | tail -n 1 || true)
        if [[ -n "$test_line" ]]; then
          echo "combo=${tag} | rank=${rank} alpha=${alpha} last_layer_only=${last_only} bal=${bal} info=${info} orth=${orth} | ${test_line}" >> "$result_file"
        else
          echo "combo=${tag} | rank=${rank} alpha=${alpha} last_layer_only=${last_only} bal=${bal} info=${info} orth=${orth} | NO_TEST_RESULT (see ${log_path})" >> "$result_file"
        fi
      else
        echo "combo=${tag} | rank=${rank} alpha=${alpha} last_layer_only=${last_only} bal=${bal} info=${info} orth=${orth} | FAILED (see ${log_path})" >> "$result_file"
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

echo ""
echo "==== ${category}: all 8 combos by ndcg@10 (shard ${shard_idx}/${shard_n}) ===="
if grep -q "Test Results" "$result_file"; then
  rank_rows < "$result_file" | cut -f2-
else
  echo "(no Test Results recorded yet in ${result_file})"
fi

echo ""
echo "==== ${category}: marginal mean ndcg@10 per weight level ===="
awk '
  /^combo=/ {
    # tag must be b<bal>_i<info>_o<orth>
    p = index($0, " | "); if (p == 0) next
    tag = substr($0, 7, p - 7)
    if (tag !~ /^b[^_]+_i[^_]+_o[^_]+$/) next
    if (!match($0, /ndcg@10.: [0-9.]+/)) next
    v = substr($0, RSTART, RLENGTH); sub(/.*: /, "", v)
    split(tag, a, "_")
    bk = substr(a[1], 2); ik = substr(a[2], 2); ok = substr(a[3], 2)
    sb[bk] += v; cb[bk]++
    si[ik] += v; ci[ik]++
    so[ok] += v; co[ok]++
  }
  END {
    if (!length(cb) && !length(ci) && !length(co)) { print "(no data yet)"; exit }
    nb = split("0.003 0.01", B, " ")
    ni = split("0.01 0.03",  I, " ")
    no = split("0.01 0.1",   O, " ")
    fmt = "%-20s %-8s %s\n"
    printf fmt, "weight", "value", "mean ndcg@10"
    for (j = 1; j <= nb; j++) {
      k = B[j]; printf fmt, "crowd_bal_weight", k, (cb[k] ? sprintf("%.4f (n=%d)", sb[k]/cb[k], cb[k]) : "n/a")
    }
    for (j = 1; j <= ni; j++) {
      k = I[j]; printf fmt, "crowd_info_weight", k, (ci[k] ? sprintf("%.4f (n=%d)", si[k]/ci[k], ci[k]) : "n/a")
    }
    for (j = 1; j <= no; j++) {
      k = O[j]; printf fmt, "crowd_orth_weight", k, (co[k] ? sprintf("%.4f (n=%d)", so[k]/co[k], co[k]) : "n/a")
    }
  }
' "$result_file"

echo ""
echo "Done. Logs in ${log_dir}, results appended to ${result_file}"
