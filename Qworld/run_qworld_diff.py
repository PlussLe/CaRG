"""

用法:
    python run_qworld_diff.py -o output/qworld_criteria_diff_gemini.json
    python run_qworld_diff.py -o output/qworld_criteria_diff_gemini.json --model gemini-3.1-pro-preview --workers 8
    python run_qworld_diff.py -o output/qworld_criteria_diff_gemini.json --resume
    python run_qworld_diff.py -o output/qworld_criteria_diff_gemini.json --max-samples 10 --debug
"""

import argparse
import json
import logging
import os
import sys
from typing import Dict, List, Optional

# ==================== 日志 ====================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
_logger = logging.getLogger(__name__)

# ==================== 常量 ====================

BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
QWORLD_DIR = os.path.join(BASE_DIR, "github.com", "mims-harvard", "Qworld.git")

INPUT_FILE  = ""
OUTPUT_DIR  = os.path.join(BASE_DIR, "output")
OUTPUT_FILE = os.path.join(OUTPUT_DIR, "qworld_criteria_diff_gemini.json")

# 默认 API Key 池（与 run_qworld.py / compare_rubric.py 保持完全一致）
_DEFAULT_API_KEYS = [
]

_BASE_URL = ""


# ==================== 数据加载 ====================

def load_input(filepath: str) -> List[Dict]:
    """
    加载 score_diff JSON 文件，构建为 Qworld 所需的 list[dict] 格式。

    输入格式（score_diff_*.json）：
      [{"query": "...", "answer_A得分": ..., "answer_B得分": ..., "得分高者": "..."}, ...]

    输出格式（Qworld list）：
      [{"id": "0", "question": "..."}, {"id": "1", "question": "..."}, ...]

    query_id 使用列表下标 str(idx) 代替。
    """
    _logger.info(f"加载输入文件: {filepath}")
    with open(filepath, "r", encoding="utf-8") as f:
        diff_data: list[dict] = json.load(f)

    items = []
    for idx, item in enumerate(diff_data):
        query = item.get("query", "")
        if not query:
            continue
        items.append({
            "id":       str(idx),
            "question": query,
        })

    _logger.info(f"已从 score_diff 格式构建 {len(items)} 条记录（query → question, idx → id）")
    return items


# ==================== 主流程 ====================

def run(
    input_file: str  = INPUT_FILE,
    output_file: str = OUTPUT_FILE,
    model: str       = "",
    base_url: str    = _BASE_URL,
    api_keys: Optional[List[str]] = None,
    temperature: float = 0.4,
    n_scenario_expands: int = 3,
    n_perspective_expands: int = 4,
    n_criteria_expands: int = 3,
    dedup_threshold: float = 0.6,
    max_workers: int = 8,
    max_retries: int = 10,
    max_samples: int = 0,
    resume: bool = False,
    debug: bool = False,
    init_scenarios: int = 2,
    init_perspectives: int = 2,
):
    # ---- 将 Qworld 包目录加入 sys.path ----
    if QWORLD_DIR not in sys.path:
        sys.path.insert(0, QWORLD_DIR)

    from qworld import CriteriaGenerator  # noqa: E402

    # ---- API Key 池处理 ----
    # 优先级：命令行 --api-keys > 环境变量 AIGC_API_KEYS > 默认内置池
    env_keys = [
        k.strip()
        for k in os.environ.get("AIGC_API_KEYS", "").split(",")
        if k.strip()
    ]
    if api_keys:
        resolved_keys = list(api_keys)
        _logger.info(f"使用命令行传入的 API Key 池（{len(resolved_keys)} 个 key）")
    elif env_keys:
        resolved_keys = env_keys
        _logger.info(f"使用环境变量 AIGC_API_KEYS 中的 Key 池（{len(resolved_keys)} 个 key）")
    else:
        resolved_keys = list(_DEFAULT_API_KEYS)
        _logger.info(f"使用默认内置 API Key 池（{len(resolved_keys)} 个 key）")

    # ---- 加载输入数据 ----
    items = load_input(input_file)

    if max_samples > 0:
        items = items[:max_samples]
        _logger.info(f"--max-samples={max_samples}，截取前 {len(items)} 条")

    # ---- 断点续传：过滤已处理记录 ----
    existing: List[Dict] = []
    if resume and os.path.exists(output_file):
        try:
            with open(output_file, "r", encoding="utf-8") as f:
                existing = json.load(f)
            done_ids = {
                r.get("id") or r.get("prompt_id")
                for r in existing
                if "final_criteria" in r
            }
            items = [item for item in items if item.get("id") not in done_ids]
            _logger.info(f"断点续传：已完成 {len(done_ids)} 条，剩余 {len(items)} 条待处理")
        except Exception as e:
            _logger.warning(f"读取已有输出失败，将从头开始: {e}")
            existing = []

    if not items:
        _logger.info("没有需要处理的记录，退出。")
        return

    _logger.info(f"待处理 {len(items)} 条 | 模型: {model} | 并发: {max_workers}")
    _logger.info(f"base_url: {base_url}")
    _logger.info(
        f"pipeline 参数: init_scenarios={init_scenarios}, init_perspectives={init_perspectives}, "
        f"scenario_expands={n_scenario_expands}, "
        f"perspective_expands={n_perspective_expands}, "
        f"criteria_expands={n_criteria_expands}, "
        f"dedup_threshold={dedup_threshold}"
    )

    # ---- 初始化 CriteriaGenerator（provider）----
    gen = CriteriaGenerator(
        model=model,
        base_url=base_url,
        api_keys=resolved_keys,   
        temperature=temperature,
        n_scenario_expands=n_scenario_expands,
        n_perspective_expands=n_perspective_expands,
        n_criteria_expands=n_criteria_expands,
        dedup_threshold=dedup_threshold,
        max_workers=max_workers,
        max_retries=max_retries,
        debug=debug,
        init_scenarios=init_scenarios,
        init_perspectives=init_perspectives,
    )

    _logger.info(f"provider: {gen.provider}")  

    # ---- 生成 ----
    results = gen.generate(items)

    # ---- 合并并保存 ----
    all_results = existing + (results if isinstance(results, list) else [results])
    os.makedirs(os.path.dirname(output_file) or ".", exist_ok=True)
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)

    success = sum(1 for r in results if "error" not in r) if isinstance(results, list) else (1 if "error" not in results else 0)
    total = len(results) if isinstance(results, list) else 1
    _logger.info(f"✅ 完成！成功: {success}/{total}。结果已保存至: {output_file}")


# ==================== 入口 ====================

def main():
    parser = argparse.ArgumentParser(
        description="运行 Qworld Criteria Generator（diff 输入版）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "-i", "--input", default=INPUT_FILE,
        help=f"输入 JSON 文件路径（score_diff_*.json 格式，默认: {INPUT_FILE}）",
    )
    parser.add_argument(
        "-o", "--output", default=OUTPUT_FILE,
        help=f"输出 JSON 文件路径（默认: {OUTPUT_FILE}）",
    )
    parser.add_argument(
        "-m", "--model", default="",
        help="模型名称（默认: ）",
    )
    parser.add_argument(
        "--base-url", default=_BASE_URL,
        help=f"API base URL（默认: {_BASE_URL}）",
    )
    parser.add_argument(
        "--api-keys", default=None,
        help="逗号分隔的 API Key 列表（覆盖默认池和 AIGC_API_KEYS 环境变量）",
    )
    parser.add_argument(
        "--temperature", type=float, default=0.4,
        help="生成温度（默认: 0.4）",
    )
    parser.add_argument(
        "--n-scenario-expands", type=int, default=3,
        help="Scenario 扩展轮数（默认: 3）",
    )
    parser.add_argument(
        "--n-perspective-expands", type=int, default=4,
        help="Perspective 扩展轮数（默认: 4）",
    )
    parser.add_argument(
        "--init-scenarios", type=int, default=2,
        help="初始生成的 Scenario 数量（默认: 2）",
    )
    parser.add_argument(
        "--init-perspectives", type=int, default=2,
        help="每个 Scenario 初始生成的 Perspective 数量（默认: 2）",
    )
    parser.add_argument(
        "--n-criteria-expands", type=int, default=3,
        help="Criteria 扩展轮数（默认: 3）",
    )
    parser.add_argument(
        "--dedup-threshold", type=float, default=0.6,
        help="去重余弦相似度阈值（默认: 0.6）",
    )
    parser.add_argument(
        "--workers", type=int, default=8,
        help="并发线程数（默认: 8）",
    )
    parser.add_argument(
        "--max-retries", type=int, default=10,
        help="LLM 调用最大重试次数（默认: 10）",
    )
    parser.add_argument(
        "--max-samples", type=int, default=0,
        help="最多处理条数，0 表示全部（默认: 0）",
    )
    parser.add_argument(
        "--resume", action="store_true",
        help="开启断点续传，跳过已有 final_criteria 的记录",
    )
    parser.add_argument(
        "--debug", action="store_true",
        help="输出 LLM 原始响应（调试用）",
    )

    args = parser.parse_args()

    # 解析 api_keys 参数
    api_keys = None
    if args.api_keys:
        api_keys = [k.strip() for k in args.api_keys.split(",") if k.strip()]
        _logger.info(f"命令行 api_keys: {len(api_keys)} 个")

    run(
        input_file=args.input,
        output_file=args.output,
        model=args.model,
        base_url=args.base_url,
        api_keys=api_keys,
        temperature=args.temperature,
        n_scenario_expands=args.n_scenario_expands,
        n_perspective_expands=args.n_perspective_expands,
        n_criteria_expands=args.n_criteria_expands,
        dedup_threshold=args.dedup_threshold,
        max_workers=args.workers,
        max_retries=args.max_retries,
        max_samples=args.max_samples,
        resume=args.resume,
        debug=args.debug,
        init_scenarios=args.init_scenarios,
        init_perspectives=args.init_perspectives,
    )


if __name__ == "__main__":
    main()
