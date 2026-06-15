"""

用法:
    # 基础用法（使用默认 Key 池 + gpt-4.1 模型）
    python run_qworld.py -i data/sampled_querys_600.json -o output/qworld_criteria_gpt-4.1.json

    # 指定模型和线程数
    python run_qworld.py -i data/sampled_querys_600.json -o output/qworld_criteria_gpt-4.1.json \\
        --model gpt-4.1 --workers 8

    # 断点续传
    python run_qworld.py -i data/sampled_querys_600.json -o output/qworld_criteria_gpt-4.1.json --resume

    # 限制样本数，调试用
    python run_qworld.py -i data/sampled_querys_600.json -o output/qworld_criteria_gpt-4.1.json \\
        --max-samples 10 --debug

    # 自定义 API Key 列表（覆盖默认池）
    python run_qworld.py -i data/sampled_querys_600.json -o output/qworld_criteria_gpt-4.1.json \\
        --api-keys "key1,key2,key3"

    # 通过环境变量传入 Key 池
    AIGC_API_KEYS="key1,key2,key3" python run_qworld.py ...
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

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
QWORLD_DIR = os.path.join(BASE_DIR, "github.com", "mims-harvard", "Qworld.git")

# 默认 API Key 池（与 compare_rubric.py / generate_rubric.py 保持完全一致）
_DEFAULT_API_KEYS = [
]

_BASE_URL = ""


# ==================== 数据加载 ====================

def load_input(filepath: str) -> List[Dict]:
    """
    加载输入文件，统一转换为 Qworld 所需的 list[dict] 格式。

    支持两种输入格式：
    1. dict of dict（sampled_query_ids.json 格式）：以 query_id 为 key
    2. list of dict（Qworld 原生格式）：直接使用

    返回的每条记录必须包含：
      - "id": 唯一标识
      - "question": 用于生成 criteria 的文本（使用 keyword 字段）
    可选保留：first_cate, second_cate, third_cate 等额外字段
    """
    _logger.info(f"加载输入文件: {filepath}")
    with open(filepath, "r", encoding="utf-8") as f:
        raw = json.load(f)

    if isinstance(raw, dict):
        # sampled_query_ids.json 格式: {query_id: {keyword, first_cate, ...}}
        items = []
        for query_id, info in raw.items():
            item = {"id": query_id}
            # 优先使用 keyword 作为 question，其次 query
            item["question"] = info.get("keyword") or info.get("query") or ""
            # 保留其他字段
            for k, v in info.items():
                if k not in ("keyword", "query"):
                    item[k] = v
            items.append(item)
        _logger.info(f"已从 dict 格式转换 {len(items)} 条记录（keyword → question）")
        return items

    elif isinstance(raw, list):
        # Qworld 原生格式: [{id, question, ...}, ...]
        for i, item in enumerate(raw):
            if "id" not in item:
                item["id"] = str(i)
            if "question" not in item:
                # 尝试从 query / keyword 字段获取
                item["question"] = item.get("query") or item.get("keyword") or ""
        _logger.info(f"已加载 list 格式 {len(raw)} 条记录")
        return raw

    else:
        raise ValueError(f"不支持的输入格式：{type(raw)}")


# ==================== 主流程 ====================

def run(
    input_file: str,
    output_file: str,
    model: str = "gpt-4.1",
    base_url: str = _BASE_URL,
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
        api_keys=resolved_keys,   # 传入 key 池，自动激活  provider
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

    _logger.info(f"provider: {gen.provider}")  # 应输出 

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
        description="运行 Qworld Criteria Generator",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "-i", "--input", required=True,
        help="输入 JSON 文件路径（dict 格式或 Qworld list 格式均支持）",
    )
    parser.add_argument(
        "-o", "--output", required=True,
        help="输出 JSON 文件路径",
    )
    parser.add_argument(
        "-m", "--model", default="",
        help="模型名称（默认:）",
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
        help="初始生成的 Scenario 数量，直接写入 prompt 约束 LLM（默认: 2，控制成本）",
    )
    parser.add_argument(
        "--init-perspectives", type=int, default=2,
        help="每个 Scenario 初始生成的 Perspective 数量，直接写入 prompt 约束 LLM（默认: 2，控制成本）",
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
