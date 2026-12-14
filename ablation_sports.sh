#!/usr/bin/env bash
# ============================================================================
# Ablation study for the Sports_and_Outdoors configuration
# ============================================================================
# Base configuration (mirrors run_grid_crowd_sports.sh):
#   --model=CSA --category=Sports_and_Outdoors --lr=0.01 --temperature=0.03
#   --n_codebook=16 --code_weight_tau=2.0
#   --adapter_rank=2 --adapter_alpha=1                       (scale = 0.5)
#   --crowd_bal_weight=0.5 --crowd_info_weight=0.5 --crowd_orth_weight=0.5
#   --mlora_last_layer_only=false     (adapters on BOTH layers)
#   --user_sid_level_emb=true --user_sid_level_scale=true
#   --user_group_token_num=3
#
# The MLoRA config is pinned explicitly (rank=2, alpha=1, all-layers) so the
# ablation is reproducible regardless of config.yaml defaults.
#
# Runs, in order (same as ablation_toys.sh):
#   full             baseline, everything on (= the manual command above)
#   no_shared_kv     -shared K/V: all 8 global tokens removed
#                    (6 user-SID tokens + user vector + crowd-mean vector)
#   no_mlora         -MLoRA: per-crowd LoRA adapters on Q and V removed
#   no_crowd_cluster -differentiable crowd repr removed, i.e. the
#                    `2*sigmoid(Linear(d))` gate on the last hidden layer
#                    plus the soft clustering; MLoRA falls back to the
#                    fixed crowd id = SID digit 0
#   no_bal           -balance loss: --crowd_bal_weight=0
#   no_info          -InfoNCE loss: --crowd_info_weight=0
#   no_orth          -orthogonality loss: --crowd_orth_weight=0
#   user_vec_only    -only the user's own vector as the single shared
#                    token (no user-SID tokens, no group-mean token)
#
# Each run appends one `ablation=<tag> | ... | Test Results: ...` row to
# $result_file (same shape as the grid-search output) and tees the full log
# to $log_dir/<tag>.log. Finished rows are skipped on re-run, so the study is
# resumable after an interruption.
#
# Usage:
#   bash ablation_sports.sh                       # all 4 runs
#   GPU_ID=1 bash ablation_sports.sh              # pick the GPU
#   SKIP_BASELINE=1 bash ablation_sports.sh       # skip `full` (reuse the grid result)
#   PYTHON_BIN=python3 bash ablation_sports.sh    # host without `python` on PATH
#
# NOTE: `set -e` is deliberately NOT used - one failing run must not abort
# the remaining ones. Failures are recorded and retried on the next call.
# ============================================================================
set -uo pipefail

category="Sports_and_Outdoors"

# Best hyper-parameters found by the grid search (see run_grid_crowd_sports.sh);
# the loss weights follow the pinned three-dataset setting.
base_args="--model=CSA \
--category=${category} \
--lr=0.01 \
--temperature=0.03 \
--n_codebook=16 \
--code_weight_tau=2.0 \
--adapter_rank=2 \
--adapter_alpha=1 \
--crowd_bal_weight=0.5 \
--crowd_info_weight=0.5 \
--crowd_orth_weight=0.5 \
--mlora_last_layer_only=false \
--user_sid_level_emb=true \
--user_sid_level_scale=true \
--user_group_token_num=3"

# Results go to NEW files (tagged with the pinned rank/alpha) - the rows in
# the old ablation_results_<category>.txt were produced with different
# hyper-parameters and would otherwise be SKIPped as "already done".
RESULT_TAG="${RESULT_TAG:-r2a1}"
log_dir="${LOG_DIR:-logs_ablation_${RESULT_TAG}/${category}}"
result_file="${RESULT_FILE:-ablation_results_${category}_${RESULT_TAG}.txt}"

gpu_id="${GPU_ID:-0}"
PYTHON_BIN="${PYTHON_BIN:-python}"

# Extra flags appended to every run (empty by default). Set for example
# EXTRA_ARGS="--cache_dir=/data/cache" when the cache lives elsewhere.
EXTRA_ARGS="${EXTRA_ARGS:-}"

# Set to 1 to skip the `full` baseline (e.g. already recorded by the grid sweep).
SKIP_BASELINE="${SKIP_BASELINE:-0}"

mkdir -p "$log_dir"
if [[ ! -f "$result_file" ]]; then
  echo "# Ablation results, category=${category}" > "$result_file"
fi

# ── One experiment ──────────────────────────────────────────────────────────
# run_one <tag> <human-readable note> [extra flags...]
run_one() {
  local tag="$1"
  local note="$2"
  shift 2
  local extra="$*"

  # Resume: only skip a run that actually produced a Test Results line.
  # FAILED / NO_TEST_RESULT entries are retried.
  if grep -q "^ablation=${tag} .*Test Results" "$result_file" 2>/dev/null; then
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
      echo "ablation=${tag} | ${note} | ${test_line}" >> "$result_file"
    else
      echo "ablation=${tag} | ${note} | NO_TEST_RESULT (see ${log_path})" >> "$result_file"
    fi
  else
    echo "ablation=${tag} | ${note} | FAILED (see ${log_path})" >> "$result_file"
  fi
}

# ── The eight runs ─────────────────────────────────────────────────────────
if [[ "${SKIP_BASELINE}" != "1" ]]; then
  run_one full "baseline: shared-KV + MLoRA + crowd clustering"
fi

run_one no_shared_kv \
  "w/o shared K/V (8 global tokens: 6 user-SID + user vec + crowd mean)" \
  --use_user_kv=false

run_one no_mlora \
  "w/o MLoRA (per-crowd LoRA on Q and V)" \
  --use_mlora=false

run_one no_crowd_cluster \
  "w/o differentiable crowd repr (2*sigmoid gate + soft clustering)" \
  --use_crowd_cluster=false

# ── Loss-weight ablations: switch ONE auxiliary loss off at a time ────────
run_one no_bal \
  "w/o balance loss (crowd_bal_weight=0)" \
  --crowd_bal_weight=0

run_one no_info \
  "w/o InfoNCE loss (crowd_info_weight=0)" \
  --crowd_info_weight=0

run_one no_orth \
  "w/o orthogonality loss (crowd_orth_weight=0)" \
  --crowd_orth_weight=0

# ── Shared-token ablation: keep ONLY the user's own vector ─────────────
run_one user_vec_only \
  "only the user's own vector token (no user-SID tokens, no group-mean)" \
  --use_user_sid_tokens=false \
  --use_group_vec_global=false

# ── Summary ───────────────────────────────────────────────────────────────
echo ""
echo "==== ${category}: ablation summary sorted by ndcg@10 ===="
if grep -q "Test Results" "$result_file" 2>/dev/null; then
  awk 'match($0, /ndcg@10.: [0-9.]+/) {
         v = substr($0, RSTART, RLENGTH); sub(/.*: /, "", v);
         printf "%.6f\t%s\n", v, $0
       }' "$result_file" | sort -rn | cut -f2-
else
  echo "(no Test Results recorded yet in ${result_file})"
fi

# ── Delta against the baseline ────────────────────────────────────────────
base=$(sed -n 's/^ablation=full .*ndcg@10.: \([0-9.]*\).*/\1/p' "$result_file" 2>/dev/null | head -n 1)
if [[ -n "${base}" ]]; then
  echo ""
  echo "==== Delta vs baseline (ndcg@10) ===="
  printf '%-18s %10s %10s\n' "variant" "ndcg@10" "delta"
  # sort by the ndcg@10 column (field 2), best first, baseline included
  sed -n 's/^ablation=\([^ ]*\) .*ndcg@10.: \([0-9.]*\).*/\1 \2/p' "$result_file" \
    | while read -r tag v; do
        awk -v t="${tag}" -v v="${v}" -v b="${base}" \
            'BEGIN { printf "%-18s %10.6f %+10.6f\n", t, v, v - b }'
      done | sort -k2 -rn
  echo ""
  echo "(baseline ndcg@10 = ${base}; |delta| below the run-to-run noise"
  echo " is not a real effect - calibrate it by repeating one variant)"
else
  echo ""
  echo "Baseline row (\`full\`) missing - re-run with SKIP_BASELINE=0 to get deltas."
fi

echo ""
echo "Done. Logs in ${log_dir}, results in ${result_file}"
