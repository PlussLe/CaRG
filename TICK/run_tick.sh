#!/bin/bash
# =============================================================================
# run_tickq.sh -- TICK-Q Rubric generation script (multi-model serial)
# =============================================================================
# Usage:
#   bash run_tickq.sh
#
# Each model runs independently, with output file suffix _${model}.json, e.g.:
#   output/rubric_output_tickq_gemini-3.1-pro-preview.json
#   output/rubric_output_tickq_gpt-4.1.json
# =============================================================================

# ── Activate conda environment ─────────────────────────────────────────────
source activate 

# ── Path configuration ──────────────────────────────────────────────────────
SCRIPT_DIR=""
OUTPUT_DIR="${SCRIPT_DIR}/output"
INPUT_FILE=""

# ── Common parameters ───────────────────────────────────────────────────────
WORKERS=8
RETRIES=20
MAX_SAMPLES=0        # 0 = all
TEMPERATURE=0.6
MAX_TOKENS=8192

# ── Model list (run serially) ───────────────────────────────────────────────
MODELS=(
)

# ── Run each model serially ─────────────────────────────────────────────────
for MODEL in "${MODELS[@]}"; do
    OUTPUT_FILE="${OUTPUT_DIR}/rubric_output_tick_${MODEL}.json"

    echo "============================================================"
    echo "  Model: ${MODEL}"
    echo "  Input: ${INPUT_FILE}"
    echo "  Output: ${OUTPUT_FILE}"
    echo "  Start time: $(date '+%Y-%m-%d %H:%M:%S')"
    echo "============================================================"

    python "${SCRIPT_DIR}/rubric_generation.py" \
        --input      "${INPUT_FILE}"  \
        --output     "${OUTPUT_FILE}" \
        --model      "${MODEL}"       \
        --workers    "${WORKERS}"     \
        --retries    "${RETRIES}"     \
        --max_samples "${MAX_SAMPLES}" \
        --temperature "${TEMPERATURE}" \
        --max_tokens  "${MAX_TOKENS}"

    EXIT_CODE=$?
    if [ ${EXIT_CODE} -ne 0 ]; then
        echo "Model ${MODEL} failed (exit code: ${EXIT_CODE}), skipping subsequent models"
        exit ${EXIT_CODE}
    fi

    echo "Model ${MODEL} completed, output: ${OUTPUT_FILE}"
    echo ""
done

echo "All models completed!"
