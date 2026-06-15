#!/usr/bin/env bash
# =============================================================================
# run_qworld.sh -- Invoke run_qworld.py to generate Criteria/Rubric (multi-model serial)
# Usage: bash run_qworld.sh
# Each model runs independently, with output file suffix _${model}.json, e.g.:
#   output/qworld_criteria_gpt-4.1.json
#   output/qworld_criteria_gpt-4o-mini.json
# =============================================================================

# ========================= [Configuration: modify as needed] =========================

# ---------- Input file ----------
INPUT_FILE=""
OUTPUT_DIR=""

# ---------- Model list (run serially) ----------
MODELS=(
)

# ---------- API call parameters ----------
BASE_URL="" # API base URL
TEMPERATURE=0.0                                       # Generation temperature
MAX_RETRIES=20                                        # Retry count on failure
WORKERS=8                                             # Concurrent thread count
MAX_SAMPLES=0                                         # Max records to process, 0 = all (set to 10 for debugging)

# ---------- Pipeline hyperparameters ----------

INIT_SCENARIOS=1         # Initial number of scenarios S (written into prompt, controls cost)
INIT_PERSPECTIVES=1      # Initial number of perspectives P (written into prompt, controls cost)
N_SCENARIO_EXPANDS=0     # Scenario expansion rounds (0 = no expansion beyond initial S)
N_PERSPECTIVE_EXPANDS=0  # Perspective expansion rounds (0 = no expansion beyond initial P)
N_CRITERIA_EXPANDS=1     # Criteria expansion rounds
DEDUP_THRESHOLD=0.8      # Deduplication cosine similarity threshold

# ---------- GPU device ----------
# compare_rubric.py / run_qworld.py use API calls, no local GPU model is loaded.
# If other GPU tasks need resource isolation on the node, specify visible GPU IDs here (e.g. 0, 1, 0,1).
# Leave empty for no restriction.
CUDA_VISIBLE_DEVICES=0

# ---------- Resume / debug switches (true/false) ----------
RESUME=true   # true = skip records with existing final_criteria
DEBUG=false    # true = print raw LLM responses

# =======================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_SCRIPT="${SCRIPT_DIR}/run_qworld.py"
# Actual location of the qworld package; add to PYTHONPATH so Python can import it
QWORLD_PKG_DIR="${SCRIPT_DIR}/github.com/mims-harvard/Qworld.git"

# ---------- Check input file ----------
if [[ ! -f "${INPUT_FILE}" ]]; then
    echo "Input file not found: ${INPUT_FILE}"
    exit 1
fi

# ---------- Ensure output directory exists ----------
mkdir -p "${OUTPUT_DIR}"

# ---------- Activate Conda environment ----------
source activate 

# ---------- Build optional flag arguments ----------
EXTRA_ARGS=()
[[ "${RESUME}" == "true" ]] && EXTRA_ARGS+=("--resume")
[[ "${DEBUG}"  == "true" ]] && EXTRA_ARGS+=("--debug")

# ---------- Run each model serially ----------
for MODEL in "${MODELS[@]}"; do
    OUTPUT_FILE="${OUTPUT_DIR}/qworld_criteria_${MODEL}.json"

    echo "============================================================"
    echo "  Model: ${MODEL}"
    echo "  Input: ${INPUT_FILE}"
    echo "  Output: ${OUTPUT_FILE}"
    echo "  Start time: $(date '+%Y-%m-%d %H:%M:%S')"
    echo "  init_scenarios    : ${INIT_SCENARIOS}  (S)"
    echo "  init_perspectives : ${INIT_PERSPECTIVES}  (P)"
    echo "  scenario_expands  : ${N_SCENARIO_EXPANDS}"
    echo "  perspective_expands: ${N_PERSPECTIVE_EXPANDS}"
    echo "  criteria_expands  : ${N_CRITERIA_EXPANDS}"
    echo "  dedup_threshold   : ${DEDUP_THRESHOLD}"
    echo "  resume            : ${RESUME}  |  debug: ${DEBUG}"
    echo "  CUDA_VISIBLE      : ${CUDA_VISIBLE_DEVICES}"
    echo "============================================================"

    CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES} \
    python "${PYTHON_SCRIPT}" \
        --input                  "${INPUT_FILE}"           \
        --output                 "${OUTPUT_FILE}"          \
        --model                  "${MODEL}"                \
        --base-url               "${BASE_URL}"             \
        --temperature            "${TEMPERATURE}"          \
        --workers                "${WORKERS}"              \
        --max-retries            "${MAX_RETRIES}"          \
        --max-samples            "${MAX_SAMPLES}"          \
        --n-scenario-expands     "${N_SCENARIO_EXPANDS}"   \
        --n-perspective-expands  "${N_PERSPECTIVE_EXPANDS}" \
        --n-criteria-expands     "${N_CRITERIA_EXPANDS}"   \
        --dedup-threshold        "${DEDUP_THRESHOLD}"      \
        --init-scenarios         "${INIT_SCENARIOS}"       \
        --init-perspectives      "${INIT_PERSPECTIVES}"    \
        ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}

    EXIT_CODE=$?
    if [ ${EXIT_CODE} -ne 0 ]; then
        echo "Model ${MODEL} failed (exit code: ${EXIT_CODE}), skipping subsequent models"
        exit ${EXIT_CODE}
    fi

    echo "Model ${MODEL} completed, output: ${OUTPUT_FILE}"
    echo ""
done

echo "All models completed!"
