"""
build_data.py
根据 query 调用大模型，生成结构化的「评估维度（Dimensions）」。

用法:
    python build_data.py \
        --input  data/sampled_query_ids.json \
        --output data/dimensions_output.json \
        --api_key <YOUR_API_KEY> \
        --model  Qwen3-235B-A22B \
        --prompt_version v1 \
        --workers 8
"""

import argparse
import json
import logging
import os
import random
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from openai import OpenAI

from prompt import get_prompt, SUPPORTED_VERSIONS

# ==================== API Key 池 ====================

_env_keys = [
    k.strip()
    for k in os.environ.get("AIGC_API_KEYS", "").split(",")
    if k.strip()
]

API_KEYS = _env_keys or [
]


def pick_api_key() -> str:
    """从 API_KEYS 列表中随机取一个 key 返回。"""
    return random.choice(API_KEYS)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
_logger = logging.getLogger(__name__)


# ==================== LLM 调用封装 ====================

class DimensionGenerator:
    """调用大模型生成评估维度"""

    def __init__(
        self,
        base_url: str = "",
        model: str = "",
        temperature: float = 0.6,
        max_tokens: int = 4096,
        retries: int = 3,
        prompt_version: str = "v1",
    ):
        self.base_url = base_url
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.retries = retries
        self.prompt_cfg = get_prompt(prompt_version)

    def generate(self, query: str, first_cate: str = "") -> dict | None:
        """
        对单条 query 生成评估维度。
        返回解析后的 dict，或 None（失败）。
        """
        user_content = self.prompt_cfg.user_template.format(
            first_cate=first_cate or "未知", query=query
        )

        for attempt in range(1, self.retries + 1):
            try:
                # 每次请求随机选取一个 API Key，分散并发压力
                api_key = pick_api_key()
                client = OpenAI(api_key=api_key, base_url=self.base_url)
                response = client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": self.prompt_cfg.system},
                        {"role": "user", "content": user_content},
                    ],
                    temperature=self.temperature,
                    max_tokens=self.max_tokens,
                )
                raw = response.choices[0].message.content
                result = self._safe_extract_json(raw)
                if result:
                    return result
                _logger.warning(f"[第{attempt}次] 解析JSON失败，原始内容: {raw[:200]}")
            except Exception as e:
                _logger.warning(f"[第{attempt}/{self.retries}次] 调用失败: {e}")
                if attempt < self.retries:
                    time.sleep(5)

        _logger.error(f"❌ query='{query[:30]}' 彻底失败，已放弃")
        return None

    @staticmethod
    def _safe_extract_json(text: str) -> dict | None:
        """从模型输出中安全提取 JSON 对象"""
        text = text.strip()
        # 去除可能的 markdown 代码块标记
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
        text = text.strip()
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            # 尝试提取 {...} 部分
            match = re.search(r"\{.*\}", text, re.DOTALL)
            if match:
                try:
                    return json.loads(match.group(0))
                except json.JSONDecodeError:
                    pass
        return None


# ==================== 并发处理 ====================

def process_single(item: tuple[str, dict], generator: DimensionGenerator) -> dict:
    """
    处理单条记录。
    item: (query_id, info_dict)  info_dict 含 keyword / first_cate / second_cate / third_cate
    """
    query_id, info = item
    keyword = info.get("keyword", "")
    first_cate = info.get("first_cate", "")

    result = generator.generate(keyword, first_cate=first_cate)

    return {
        "query_id": query_id,
        "keyword": keyword,
        "first_cate": info.get("first_cate", ""),
        "second_cate": info.get("second_cate", ""),
        "third_cate": info.get("third_cate", ""),
        "success": result is not None,
        "dimensions": result,
    }


def _build_output_path(output_file: str, prompt_version: str) -> str:
    """
    在输出路径末尾（扩展名之前）插入版本号。
    例如: data/dimensions_output.json + v1 -> data/dimensions_output_v1.json
    """
    base, ext = os.path.splitext(output_file)
    return f"{base}_{prompt_version}{ext}"


def run(
    input_file: str,
    output_file: str,
    base_url: str = "",
    model: str = "",
    temperature: float = 0.6,
    max_tokens: int = 4096,
    workers: int = 8,
    retries: int = 3,
    max_samples: int = 0,
    prompt_version: str = "v1",
):
    # 根据版本号构造实际输出路径
    versioned_output = _build_output_path(output_file, prompt_version)
    _logger.info(f"Prompt 版本: {prompt_version}")
    _logger.info(f"输出路径: {versioned_output}")

    # 加载数据
    _logger.info(f"加载数据: {input_file}")
    with open(input_file, "r", encoding="utf-8") as f:
        data: dict = json.load(f)

    items = list(data.items())
    if max_samples > 0:
        items = items[:max_samples]
    _logger.info(f"共 {len(items)} 条待处理")

    generator = DimensionGenerator(
        base_url=base_url,
        model=model,
        temperature=temperature,
        max_tokens=max_tokens,
        retries=retries,
        prompt_version=prompt_version,
    )

    results = []
    t_start = time.time()

    with ThreadPoolExecutor(max_workers=workers) as executor:
        future_to_item = {
            executor.submit(process_single, item, generator): item
            for item in items
        }

        for i, future in enumerate(as_completed(future_to_item), 1):
            try:
                res = future.result()
                results.append(res)
            except Exception as e:
                item = future_to_item[future]
                _logger.error(f"❌ query_id={item[0]} 处理异常: {e}")
                results.append({
                    "query_id": item[0],
                    "keyword": item[1].get("keyword", ""),
                    "success": False,
                    "dimensions": None,
                    "error": str(e),
                })

            if i % 50 == 0 or i == len(items):
                elapsed = time.time() - t_start
                success_count = sum(1 for r in results if r.get("success"))
                _logger.info(
                    f"进度: {i}/{len(items)} | 成功: {success_count} | 耗时: {elapsed:.1f}s"
                )

    # 保存原始逐条结果
    with open(versioned_output, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    total_elapsed = time.time() - t_start
    success_count = sum(1 for r in results if r.get("success"))
    _logger.info(
        f"✅ 完成！总计: {len(results)} | 成功: {success_count} | 失败: {len(results) - success_count} | 耗时: {total_elapsed:.1f}s"
    )
    _logger.info(f"原始结果已保存至: {versioned_output}")

    # ---- 聚合处理 ----
    aggregated = _aggregate_results(results)
    agg_file = versioned_output.replace(".json", "_aggregated.json")
    with open(agg_file, "w", encoding="utf-8") as f:
        json.dump(aggregated, f, ensure_ascii=False, indent=2)
    _logger.info(f"聚合结果已保存至: {agg_file}")


def _aggregate_results(results: list) -> dict:
    """
    对所有模型返回结果做聚合：
    - common_dimensions: 所有条目的通用维度去重汇总（按 dimension_name 去重）
    - specific_dimensions: 按一级类目分组，每个类目下的专属维度去重汇总

    返回结构：
    {
      "common_dimensions": [ {dimension_name, user_expectation, good_case, bad_case}, ... ],
      "specific_dimensions": {
        "美食": [ {dimension_name, user_expectation, good_case, bad_case}, ... ],
        "丽人": [ ... ],
        ...
      }
    }
    """
    # 用 dict 去重（以 dimension_name 为 key，保留第一次出现的完整字段）
    common_seen: dict[str, dict] = {}
    specific_seen: dict[str, dict[str, dict]] = {}  # first_cate -> {dim_name -> dim_dict}

    for record in results:
        if not record.get("success") or not record.get("dimensions"):
            continue

        dims = record["dimensions"]
        first_cate = record.get("first_cate", "未知")

        # 聚合 common_dimensions
        for dim in dims.get("common_dimensions", []):
            name = dim.get("dimension_name", "").strip()
            if name and name not in common_seen:
                common_seen[name] = dim

        # 聚合 specific_dimensions（按一级类目分组）
        if first_cate not in specific_seen:
            specific_seen[first_cate] = {}
        for dim in dims.get("specific_dimensions", []):
            name = dim.get("dimension_name", "").strip()
            if name and name not in specific_seen[first_cate]:
                specific_seen[first_cate][name] = dim

    # 转为列表格式
    aggregated = {
        "common_dimensions": list(common_seen.values()),
        "specific_dimensions": {
            cate: list(dims.values())
            for cate, dims in specific_seen.items()
        },
    }
    return aggregated


# ==================== 主入口 ====================

def main():
    parser = argparse.ArgumentParser(description=" Query 评估维度生成器")
    parser.add_argument(
        "--input",
        type=str,
        default="",
        help="输入 JSON 文件（sampled_query_ids.json 格式）",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="",
        help="输出 JSON 文件路径（版本号会自动追加到文件名末尾）",
    )
    parser.add_argument(
        "--api_key",
        type=str,
        default=None,
        help="（可选）指定单个 API Key；不传则从内置 API_KEYS 列表随机选取",
    )
    parser.add_argument(
        "--base_url",
        type=str,
        default="",
        help="API Base URL",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="",
        help="模型名称",
    )
    parser.add_argument("--temperature", type=float, default=0.6, help="温度参数")
    parser.add_argument("--max_tokens", type=int, default=4096, help="最大 token 数")
    parser.add_argument("--workers", type=int, default=8, help="并发线程数")
    parser.add_argument("--retries", type=int, default=3, help="失败重试次数")
    parser.add_argument(
        "--max_samples",
        type=int,
        default=0,
        help="最多处理多少条（0 表示全部）",
    )
    parser.add_argument(
        "--prompt_version",
        type=str,
        default="v1",
        choices=SUPPORTED_VERSIONS,
        help=f"Prompt 版本，可选: {SUPPORTED_VERSIONS}",
    )

    args = parser.parse_args()

    # 如果命令行传入了单个 key，则覆盖 API_KEYS 列表
    if args.api_key:
        global API_KEYS
        API_KEYS = [args.api_key]

    run(
        input_file=args.input,
        output_file=args.output,
        base_url=args.base_url,
        model=args.model,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        workers=args.workers,
        retries=args.retries,
        max_samples=args.max_samples,
        prompt_version=args.prompt_version,
    )


if __name__ == "__main__":
    main()
