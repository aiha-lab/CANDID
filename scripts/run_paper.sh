#!/usr/bin/env bash
# Reproduce the main OSWorld results (50-step budget). Run from the OSWorld root.
#
#   bash /path/to/CANDID/scripts/run_paper.sh qwen3vl-30b Qwen/Qwen3-VL-30B-A3B-Instruct http://localhost:8000/v1
#
# PRESET: qwen3vl-30b | qwen3vl-8b | opencua-7b   (modules enabled as in the paper)
# Set BASELINE=1 to run the same agent with both modules off, and RUNS=<n> for repeated runs.
set -euo pipefail

PRESET=${1:?preset}
MODEL=${2:?served model name}
BASE_URL=${3:-http://localhost:8000/v1}
NUM_ENVS=${NUM_ENVS:-8}
RUNS=${RUNS:-1}
RESULT_DIR=${RESULT_DIR:-./results_candid}

EXTRA=()
TAG=candid
if [[ "${BASELINE:-0}" == "1" ]]; then
    EXTRA=(--loop_recovery off --done_gating off)
    TAG=baseline
fi

for run in $(seq 1 "$RUNS"); do
    python -m candid.run \
        --preset "$PRESET" --model "$MODEL" --base_url "$BASE_URL" \
        --provider_name docker --headless --num_envs "$NUM_ENVS" \
        --max_steps 50 --sleep_after_execution 3 \
        --result_dir "$RESULT_DIR" --run_name "${PRESET}-s50-${TAG}-run${run}" \
        "${EXTRA[@]}"
done
