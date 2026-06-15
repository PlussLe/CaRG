"""
clear_data_v2.py
~~~~~~~~~~~~~~~~
Strip the category prefix from the dimension_name of each entry in
rubric_idea_v2_output.json.
The prefix has the form "【Category】 - " (e.g. "【Food】 - " or "【General】 - ").
Only the pure dimension name after the prefix is kept
(e.g. "Search Intent Semantic Alignment").
The cleaned result is saved to rubric_idea_v2_output_clear.json.

Usage:
    python clear_data_v2.py
"""

import json
import os
import re

BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "output")

INPUT_FILE  = os.path.join(OUTPUT_DIR, "rubric_idea_v2_output.json")
OUTPUT_FILE = os.path.join(OUTPUT_DIR, "rubric_idea_v2_output_clear.json")

# Match prefixes of the form "【Any Category】 - "
_PREFIX_RE = re.compile(r"^【[^】]+】\s*-\s*")


def clean_dimension_name(name: str) -> str:
    """Remove the '【Category】 - ' prefix and return the pure dimension name."""
    return _PREFIX_RE.sub("", name).strip()


def main():
    with open(INPUT_FILE, "r", encoding="utf-8") as f:
        data: list[dict] = json.load(f)

    for record in data:
        for dim in record.get("rubric_dimensions", []):
            dim["dimension_name"] = clean_dimension_name(dim["dimension_name"])

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    print(f"Done. Processed {len(data)} records. Result saved to:\n   {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
