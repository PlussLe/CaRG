#!/bin/bash
# =============================================================================
# run_bsmq.sh — BSM-Q Rubric generation script (multi-model sequential)
# =============================================================================
# Usage:
#   bash run_bsmq.sh
#
# Each model runs independently; output files are suffixed with _${model}.json,
# for example:
#   output/rubric_output_bsmq_gpt-4.1.json
#   output/rubric_output_bsmq_deepseek-v4-flash.json
# =============================================================================

# ── Activate conda environment ───────────────────────────────────────────────
source activate 

# ── Path configuration ───────────────────────────────────────────────────────
SCRIPT_DIR=""
OUTPUT_DIR=""
INPUT_FILE=""

# ── Common parameters ────────────────────────────────────────────────────────
WORKERS=8
RETRIES=20
MAX_SAMPLES=0        # 0 = all records
TEMPERATURE=0.6
MAX_TOKENS=4096

# ── Model list (executed sequentially) ──────────────────────────────────────
MODELS=(
)

# ── Ensure output directory exists ───────────────────────────────────────────
mkdir -p "${OUTPUT_DIR}"

# ── Run each model sequentially ─────────────────────────────────────────────
for MODEL in "${MODELS[@]}"; do
    OUTPUT_FILE="${OUTPUT_DIR}/rubric_output_bsmq_${MODEL}.json"

    echo "============================================================"
    echo "  Model  : ${MODEL}"
    echo "  Input  : ${INPUT_FILE}"
    echo "  Output : ${OUTPUT_FILE}"
    echo "  Start  : $(date '+%Y-%m-%d %H:%M:%S')"
    echo "============================================================"

    python "${SCRIPT_DIR}/rubric_generation.py" \
        --input       "${INPUT_FILE}"  \
        --output      "${OUTPUT_FILE}" \
        --model       "${MODEL}"       \
        --workers     "${WORKERS}"     \
        --retries     "${RETRIES}"     \
        --max_samples "${MAX_SAMPLES}" \
        --temperature "${TEMPERATURE}" \
        --max_tokens  "${MAX_TOKENS}"

    EXIT_CODE=$?
    if [ ${EXIT_CODE} -ne 0 ]; then
        echo "Model ${MODEL} failed (exit code: ${EXIT_CODE}), skipping remaining models."
        exit ${EXIT_CODE}
    fi

    echo "Model ${MODEL} finished. Output: ${OUTPUT_FILE}"
    echo ""
done

echo "All models completed!"
