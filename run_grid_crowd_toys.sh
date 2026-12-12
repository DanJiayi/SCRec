#!/usr/bin/env bash
# ============================================================================
# Grid search: MLoRA (rank x alpha)  x  learnable crowd clustering (3 losses)
# ============================================================================
# 3 ranks x 2 alpha-multipliers x 2 bal x 2 info x 2 orth = 48 combinations
#
#   adapter_rank     in {4, 8, 16}
#   adapter_alpha    in {2*rank, 4*rank}   (effective scale = alpha/rank in {2,4})
#   crowd_bal_weight in {0.003, 0.01}
#   crowd_info_weight in {0.01, 0.03}
#   crowd_orth_weight in {0.01, 0.1}
#
# MLoRA placement: this script always passes --mlora_last_layer_only=true, i.e.
# adapters live on the LAST transformer layer only (Q and V projections).
# The earlier all-layers sweep used the same result file; every row/log here
# carries a "_ll" tag suffix so the two sweeps coexist without overwriting.
#
# Usage
#   bash run_grid_crowd_toys.sh                      # single GPU, all 48
#   GPU_ID=1 bash run_grid_crowd_toys.sh              # pick the GPU
#   SHARD_N=3 SHARD_IDX=0 bash run_grid_crowd_toys.sh # shard 0 of 3 (parallel)
#   MLORA_LAST_LAYER_ONLY=false bash run_grid_crowd_toys.sh  # reproduce the
#       old all-layers sweep into a separate ".all" tag namespace
#
# Every finished combo is APPENDED to $result_file (never truncated), and
# combos that already produced a "Test Results" line are skipped on re-run,
# so the sweep is resumable after an interruption.
#
# NOTE: `set -e` is deliberately NOT used - one failing combo must not abort
# the remaining 47. Failures are recorded and retried on the next invocation.
# ============================================================================
set -uo pipefail

category="Toys_and_Games"
# Per-dataset hyper-parameters, matching the existing run_grid_*.sh scripts.
dataset_args="--n_codebook=16 --code_weight_tau=2.0"

log_dir="logs_grid/level/${category}"
result_file="grid_test_results_level_${category}.txt"

# ── MLoRA placement ─────────────────────────────────────────────────────────
# true  -> adapters on the last transformer layer only (this sweep's default)
# false -> adapters on every layer (the original all-layers sweep)
mlora_last_layer_only="${MLORA_LAST_LAYER_ONLY:-true}"

# Tag suffix: keeps this sweep's rows and per-combo logs from colliding with
# rows/logs already present in $result_file / $log_dir. The all-layers sweep
# has no suffix; the last-layer-only sweep appends "_ll" (or ".all" when
# MLORA_LAST_LAYER_ONLY=false is used to re-run the all-layers variant).
if [[ "${mlora_last_layer_only}" == "true" ]]; then
  TAG_SUFFIX="${TAG_SUFFIX:-_ll}"
else
  TAG_SUFFIX="${TAG_SUFFIX:-.all}"
fi

# Sharding for multi-GPU: run in parallel with SHARD_IDX=0,1,...,SHARD_N-1
gpu_id="${GPU_ID:-0}"
shard_idx="${SHARD_IDX:-0}"
shard_n="${SHARD_N:-1}"

# Extra flags appended to every run. The two extra global-KV tokens are ON by
# default in config.yaml; set EXTRA_ARGS="--use_user_vec_global=false \
# --use_group_vec_global=false" to factor them out of this sweep.
EXTRA_ARGS="${EXTRA_ARGS:-}"

# Python interpreter (override with PYTHON_BIN=python3 if the host
# has no `python` on PATH).
PYTHON_BIN="${PYTHON_BIN:-python}"

total=72

mkdir -p "$log_dir"
if [[ ! -f "$result_file" ]]; then
  echo "# Grid results: MLoRA x crowd clustering, category=${category}" > "$result_file"
fi

idx=0
for rank in 2 4 8; do
  for mult in 1 2 4; do
    alpha=$((rank * mult))
    for bal in 0.1 0.5; do
      for info in 0.01 0.05; do
        for orth in 0.05 0.1; do
          idx=$((idx + 1))

          # shard filter
          if (( shard_n > 1 && idx % shard_n != shard_idx )); then
            continue
          fi

          tag="r${rank}_a${alpha}_b${bal}_i${info}_o${orth}${TAG_SUFFIX}"

          # Resume: only skip a combo that actually produced a Test Results line.
          # FAILED / NO_TEST_RESULT entries are retried.
          if grep -q "^combo=${tag} .*Test Results" "$result_file" 2>/dev/null; then
            echo "[SKIP ${idx}/${total}] ${tag} (already done)"
            continue
          fi

          log_path="${log_dir}/${tag}.log"
          echo "[RUN  ${idx}/${total}] ${tag}  (gpu ${gpu_id})"

          if CUDA_VISIBLE_DEVICES="${gpu_id}" "${PYTHON_BIN}" main.py \
              --model=CSA \
              --category="${category}" \
              --lr=0.01 \
              --temperature=0.03 \
              ${dataset_args} \
              --mlora_last_layer_only="${mlora_last_layer_only}" \
              --adapter_rank="${rank}" \
              --adapter_alpha="${alpha}" \
              --crowd_bal_weight="${bal}" \
              --crowd_info_weight="${info}" \
              --crowd_orth_weight="${orth}" \
              --mlora_last_layer_only=true \
              --user_sid_level_emb=true \
              --user_sid_level_scale=false \
              ${EXTRA_ARGS} \
              2>&1 | tee "$log_path"; then
            test_line=$(grep "Test Results:" "$log_path" | grep -v "Periodic" | tail -n 1 || true)
            if [[ -n "$test_line" ]]; then
              echo "combo=${tag} | rank=${rank} alpha=${alpha} bal=${bal} info=${info} orth=${orth} | ${test_line}" >> "$result_file"
            else
              echo "combo=${tag} | rank=${rank} alpha=${alpha} bal=${bal} info=${info} orth=${orth} | NO_TEST_RESULT (see ${log_path})" >> "$result_file"
            fi
          else
            echo "combo=${tag} | rank=${rank} alpha=${alpha} bal=${bal} info=${info} orth=${orth} | FAILED (see ${log_path})" >> "$result_file"
          fi
        done
      done
    done
  done
done

# ── Summary ─────────────────────────────────────────────────────────────────
# The result file accumulates every sweep that shares this dataset, so rank
# rows twice: once for THIS sweep (tag suffix ${TAG_SUFFIX}) and once for
# everything in the file (all sweeps), to make last-layer vs all-layers
# comparisons direct.
rank_rows() {  # stdin: result rows -> "ndcg \t row", sorted best-first
  awk 'match($0, /ndcg@10.: [0-9.]+/) {
         v = substr($0, RSTART, RLENGTH); sub(/.*: /, "", v);
         printf "%.6f\t%s\n", v, $0
       }' | sort -rn
}

echo ""
echo "==== ${category}: THIS sweep (tag suffix '${TAG_SUFFIX}', shard ${shard_idx}/${shard_n}) ===="
this_rows=$(grep "^combo=" "$result_file" | grep -F "${TAG_SUFFIX} |" || true)
if [[ -n "$this_rows" ]]; then
  printf '%s\n' "$this_rows" | rank_rows | cut -f2- | head -n 10
  echo ""
  echo "Best (this sweep):"
  printf '%s\n' "$this_rows" | rank_rows | head -n 1 | cut -f2-
else
  echo "(no Test Results recorded yet for suffix '${TAG_SUFFIX}')"
fi

echo ""
echo "==== ${category}: ALL sweeps in ${result_file} ===="
if grep -q "Test Results" "$result_file"; then
  rank_rows < "$result_file" | cut -f2- | head -n 10
  echo ""
  echo "Best (all sweeps):"
  rank_rows < "$result_file" | head -n 1 | cut -f2-
else
  echo "(no Test Results recorded yet in ${result_file})"
fi
echo ""
echo "Done. Logs in ${log_dir}, results appended to ${result_file}"
