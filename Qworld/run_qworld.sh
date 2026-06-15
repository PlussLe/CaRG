#!/usr/bin/env bash
# =============================================================================
# run_qworld.sh — 调用 run_qworld.py 生成 Criteria/Rubric（多模型串行）
# 用法: bash run_qworld.sh
# 每个模型会独立跑一遍，输出文件后缀为 _${model}.json，例如：
#   output/qworld_criteria_gpt-4.1.json
#   output/qworld_criteria_gpt-4o-mini.json
# =============================================================================

# ========================= 【配置区：按需修改】 =========================

# ---------- 输入文件 ----------
INPUT_FILE=""
OUTPUT_DIR=""

# ---------- 模型列表（串行依次执行） ----------
MODELS=(
)

# ---------- 调用参数 ----------
BASE_URL="" # API base URL
TEMPERATURE=0.0                                       # 生成温度
MAX_RETRIES=20                                        # 失败重试次数
WORKERS=8                                             # 并发线程数
MAX_SAMPLES=0                                     # 最多处理条数，0 = 全部（调试时可设为 10）

# ---------- Pipeline 超参 ----------

INIT_SCENARIOS=1         # 初始 Scenario 数 S（直接写入 prompt，控制成本）
INIT_PERSPECTIVES=1      # 初始 Perspective 数 P（直接写入 prompt，控制成本）
N_SCENARIO_EXPANDS=0     # Scenario 扩展轮数（0 = 不在初始 S 之外再扩展）
N_PERSPECTIVE_EXPANDS=0  # Perspective 扩展轮数（0 = 不在初始 P 之外再扩展）
N_CRITERIA_EXPANDS=1     # Criteria 扩展轮数
DEDUP_THRESHOLD=0.8      # 去重余弦相似度阈值

# ---------- GPU 卡号 ----------
# compare_rubric.py / run_qworld.py 本身走 API，不加载本地 GPU 模型。
# 若节点上有其他 GPU 任务需要隔离资源，可在此指定可见卡号（如 0、1、0,1）。
# 留空则不限制。
CUDA_VISIBLE_DEVICES=0

# ---------- 断点续传 / 调试开关（true/false）----------
RESUME=true   # true = 跳过已有 final_criteria 的记录
DEBUG=false    # true = 打印 LLM 原始响应

# =======================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_SCRIPT="${SCRIPT_DIR}/run_qworld.py"
# qworld 包的实际位置，加入 PYTHONPATH 让 Python 能 import
QWORLD_PKG_DIR="${SCRIPT_DIR}/github.com/mims-harvard/Qworld.git"

# ---------- 检查输入文件 ----------
if [[ ! -f "${INPUT_FILE}" ]]; then
    echo "❌ 输入文件不存在: ${INPUT_FILE}"
    exit 1
fi

# ---------- 确保输出目录存在 ----------
mkdir -p "${OUTPUT_DIR}"

# ---------- 激活 Conda 环境 ----------
source activate 

# ---------- 拼接可选开关参数 ----------
EXTRA_ARGS=()
[[ "${RESUME}" == "true" ]] && EXTRA_ARGS+=("--resume")
[[ "${DEBUG}"  == "true" ]] && EXTRA_ARGS+=("--debug")

# ---------- 串行跑每个模型 ----------
for MODEL in "${MODELS[@]}"; do
    OUTPUT_FILE="${OUTPUT_DIR}/qworld_criteria_${MODEL}.json"

    echo "============================================================"
    echo "  模型: ${MODEL}"
    echo "  输入: ${INPUT_FILE}"
    echo "  输出: ${OUTPUT_FILE}"
    echo "  开始时间: $(date '+%Y-%m-%d %H:%M:%S')"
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
        echo "❌ 模型 ${MODEL} 运行失败（exit code: ${EXIT_CODE}），跳过后续模型"
        exit ${EXIT_CODE}
    fi

    echo "✅ 模型 ${MODEL} 完成，输出: ${OUTPUT_FILE}"
    echo ""
done

echo "🎉 所有模型均已完成！"
