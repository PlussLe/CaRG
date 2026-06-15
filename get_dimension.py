"""
get_embedding.py
从 dimensions_output_v2_aggregated.json 中提取维度文本，
将 dimension_name 去掉【...】 - 前缀后，
与 general_definition 拼接成 "name: definition" 格式，
分别输出 common_dimensions 和各一级类目的 specific_dimensions。
"""

import json
import re
import os

# ==================== 路径配置 ====================

INPUT_FILE = ""
OUTPUT_DIR = ""

# ==================== 工具函数 ====================

_PREFIX_RE = re.compile(r"^【[^】]*】\s*-\s*")


def strip_prefix(dimension_name: str) -> str:
    """去掉维度名称中的 【...】 - 前缀，返回纯维度名。"""
    return _PREFIX_RE.sub("", dimension_name).strip()


def build_text(dim: dict) -> str:
    """
    将单条维度记录拼接成 embedding 输入文本。
    格式: "<纯维度名>: <general_definition>"
    """
    name = strip_prefix(dim.get("dimension_name", ""))
    definition = dim.get("general_definition", "").strip()
    return f"{name}: {definition}"


# ==================== 主逻辑 ====================

def extract_texts(input_file: str = INPUT_FILE):
    """
    读取聚合 JSON，返回：
      common_texts   : list[str]  —— 通用维度文本列表
      specific_texts : dict[str, list[str]]  —— {一级类目: 文本列表}
    """
    with open(input_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    # ---------- common_dimensions ----------
    common_texts = [
        build_text(dim)
        for dim in data.get("common_dimensions", [])
    ]

    # ---------- specific_dimensions ----------
    specific_texts = {}
    for cate, dims in data.get("specific_dimensions", {}).items():
        specific_texts[cate] = [build_text(dim) for dim in dims]

    return common_texts, specific_texts


def save_texts(common_texts, specific_texts, output_dir: str = OUTPUT_DIR):
    """
    将提取结果保存为 JSON 文件：
      - common_dimension_texts.json
      - specific_dimension_texts.json
    """
    os.makedirs(output_dir, exist_ok=True)

    common_path = os.path.join(output_dir, "common_dimension_texts.json")
    with open(common_path, "w", encoding="utf-8") as f:
        json.dump(common_texts, f, ensure_ascii=False, indent=2)
    print(f"[common] 共 {len(common_texts)} 条，已保存至: {common_path}")

    specific_path = os.path.join(output_dir, "specific_dimension_texts.json")
    with open(specific_path, "w", encoding="utf-8") as f:
        json.dump(specific_texts, f, ensure_ascii=False, indent=2)
    total_specific = sum(len(v) for v in specific_texts.values())
    print(f"[specific] 共 {total_specific} 条 / {len(specific_texts)} 个类目，已保存至: {specific_path}")


def main():
    print(f"读取: {INPUT_FILE}")
    common_texts, specific_texts = extract_texts()

    # 打印前 3 条示例
    print("\n--- common_dimensions 示例 ---")
    for t in common_texts[:3]:
        print(" ", t[:100])

    print("\n--- specific_dimensions 示例（美食前3条）---")
    for t in specific_texts.get("美食", [])[:3]:
        print(" ", t[:100])

    save_texts(common_texts, specific_texts)


if __name__ == "__main__":
    main()
