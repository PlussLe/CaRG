"""
clear_data_v2.py
~~~~~~~~~~~~~~~~
将 rubric_idea_v2_output.json 中每条维度的 dimension_name 去掉
【类目】 - 前缀（如 "【美食】 - " 或 "【通用】 - "），
只保留后面的纯维度名称（如 "搜索意图语义匹配度"），
结果保存至 rubric_idea_v2_output_clear.json。

用法:
    python clear_data_v2.py
"""

import json
import os
import re

BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "output")

INPUT_FILE  = os.path.join(OUTPUT_DIR, "rubric_idea_v2_output.json")
OUTPUT_FILE = os.path.join(OUTPUT_DIR, "rubric_idea_v2_output_clear.json")

# 匹配形如 "【任意类目】 - " 的前缀
_PREFIX_RE = re.compile(r"^【[^】]+】\s*-\s*")


def clean_dimension_name(name: str) -> str:
    """去除 '【类目】 - ' 前缀，返回纯维度名称。"""
    return _PREFIX_RE.sub("", name).strip()


def main():
    with open(INPUT_FILE, "r", encoding="utf-8") as f:
        data: list[dict] = json.load(f)

    for record in data:
        for dim in record.get("rubric_dimensions", []):
            dim["dimension_name"] = clean_dimension_name(dim["dimension_name"])

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    print(f"✅ 处理完成，共 {len(data)} 条记录，结果已保存至:\n   {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
