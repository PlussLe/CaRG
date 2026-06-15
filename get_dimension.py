"""
get_dimension.py
~~~~~~~~~~~~~~~~
Extract dimension texts from dimensions_output_v2_aggregated.json.
After removing the [Category] - prefix from dimension_name,
concatenate with general_definition in the format "name: definition",
and output common_dimensions and specific_dimensions for each first-level category separately.
"""

import json
import re
import os

# ==================== Path Configuration ====================

INPUT_FILE = ""
OUTPUT_DIR = ""

# ==================== Utility Functions ====================

_PREFIX_RE = re.compile(r"^【[^】]*】\s*-\s*")


def strip_prefix(dimension_name: str) -> str:
    """Remove the [Category] - prefix from a dimension name and return the pure dimension name."""
    return _PREFIX_RE.sub("", dimension_name).strip()


def build_text(dim: dict) -> str:
    """
    Concatenate a single dimension record into embedding input text.
    Format: "<pure_dimension_name>: <general_definition>"
    """
    name = strip_prefix(dim.get("dimension_name", ""))
    definition = dim.get("general_definition", "").strip()
    return f"{name}: {definition}"


# ==================== Main Logic ====================

def extract_texts(input_file: str = INPUT_FILE):
    """
    Read the aggregated JSON and return:
      common_texts   : list[str]           -- common dimension text list
      specific_texts : dict[str, list[str]] -- {first-level category: text list}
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
    Save the extracted results as JSON files:
      - common_dimension_texts.json
      - specific_dimension_texts.json
    """
    os.makedirs(output_dir, exist_ok=True)

    common_path = os.path.join(output_dir, "common_dimension_texts.json")
    with open(common_path, "w", encoding="utf-8") as f:
        json.dump(common_texts, f, ensure_ascii=False, indent=2)
    print(f"[common] Total {len(common_texts)} entries, saved to: {common_path}")

    specific_path = os.path.join(output_dir, "specific_dimension_texts.json")
    with open(specific_path, "w", encoding="utf-8") as f:
        json.dump(specific_texts, f, ensure_ascii=False, indent=2)
    total_specific = sum(len(v) for v in specific_texts.values())
    print(f"[specific] Total {total_specific} entries / {len(specific_texts)} categories, saved to: {specific_path}")


def main():
    print(f"Reading: {INPUT_FILE}")
    common_texts, specific_texts = extract_texts()

    # Print first 3 examples
    print("\n--- common_dimensions sample ---")
    for t in common_texts[:3]:
        print(" ", t[:100])

    print("\n--- specific_dimensions sample (first 3 of first category) ---")
    first_cate = next(iter(specific_texts), None)
    if first_cate:
        for t in specific_texts[first_cate][:3]:
            print(" ", t[:100])

    save_texts(common_texts, specific_texts)


if __name__ == "__main__":
    main()
