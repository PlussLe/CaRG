#!/bin/bash
# =============================================================================
# run_tickq.sh — TICK-Q Rubric 生成脚本（多模型串行）
# =============================================================================
# 用法:
#   bash run_tickq.sh
#
# 每个模型会独立跑一遍，输出文件后缀为 _${model}.json，例如：
#   output/rubric_output_tickq_gemini-3.1-pro-preview.json
#   output/rubric_output_tickq_gpt-4.1.json
# =============================================================================

# ── 激活 conda 环境 ──────────────────────────────────────────────────────────
source activate 

# ── 路径配置 ─────────────────────────────────────────────────────────────────
SCRIPT_DIR=""
OUTPUT_DIR="${SCRIPT_DIR}/output"
INPUT_FILE=""

# ── 公共参数 ─────────────────────────────────────────────────────────────────
WORKERS=8
RETRIES=20
MAX_SAMPLES=0        # 0 = 全部
TEMPERATURE=0.6
MAX_TOKENS=8192

# ── 模型列表（串行依次执行） ──────────────────────────────────────────────────
MODELS=(
)

# ── 串行跑每个模型 ────────────────────────────────────────────────────────────
for MODEL in "${MODELS[@]}"; do
    OUTPUT_FILE="${OUTPUT_DIR}/rubric_output_tick_${MODEL}.json"

    echo "============================================================"
    echo "  模型: ${MODEL}"
    echo "  输入: ${INPUT_FILE}"
    echo "  输出: ${OUTPUT_FILE}"
    echo "  开始时间: $(date '+%Y-%m-%d %H:%M:%S')"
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
        echo "❌ 模型 ${MODEL} 运行失败（exit code: ${EXIT_CODE}），跳过后续模型"
        exit ${EXIT_CODE}
    fi

    echo "✅ 模型 ${MODEL} 完成，输出: ${OUTPUT_FILE}"
    echo ""
done

echo "🎉 所有模型均已完成！"
