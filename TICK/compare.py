"""
compare_rubric.py
~~~~~~~~~~~~~~~~~
对 rubric_output.json（source_a，纯 Query 版）与 rubric_idea_output.json
（source_b，含辅助信息版）进行逐条双盲对比评估，消除位置偏差。

每条 query 在送入 LLM 时，会**随机**决定哪份 Rubric 放入 slot-A、哪份放入
slot-B；最终结果统一映射回 source_a / source_b 标签，确保评估公平。

输出：
  data/rubric_compare_detail.json    -- 逐条对比结果（含 swap 记录与还原后的得分）
  data/rubric_compare_report.md      -- 汇总分析报告

用法:
    python compare_rubric.py
    python compare_rubric.py --workers 8 --max_samples 100
"""

import argparse
import collections
import json
import logging
import os
import random
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime

from openai import OpenAI

random.seed(42)

# ==================== 日志 ====================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
_logger = logging.getLogger(__name__)

# ==================== 常量路径 ====================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
OUTPUT_DIR = os.path.join(BASE_DIR, "output")

SOURCE_A_FILE = ""       # 纯 Query 版
SOURCE_B_FILE = ""  # 含辅助信息版
DETAIL_FILE   = os.path.join("", "gpt-4.1_rubric_compare_detail_v2_3-8_total_idea_gpt41_600_v1001.json")
REPORT_FILE   = os.path.join("", "gpt-4.1_rubric_compare_report_v2_3-8_total_idea_gpt41_600_v1001.md")
SAMPLE_IDS_FILE = ""  # 600 条白名单（空字符串表示不过滤）

# ==================== API Key 池 ====================

_env_keys = [
    k.strip()
    for k in os.environ.get("AIGC_API_KEYS", "").split(",")
    if k.strip()
]

API_KEYS = _env_keys or [
]


def pick_api_key() -> str:
    return random.choice(API_KEYS)


# ==================== Prompt ====================

SYSTEM_PROMPT = (
    '你是一位顶尖的学术级"搜索评估标准审核专家（Meta-Evaluator）"。'
    '你的核心任务是对两份不同的"打分量表（Rubric）"进行绝对客观的双盲对比与评估。'
)

USER_TEMPLATE = """\
# ⚠️ 核心背景声明 (Crucial Context)

请你牢记：这两份 Rubric 的最终用途，是用来测评大模型/智能搜索系统针对该 Query 生成的【纯文本推荐、商户列表或综合解答】的质量。

优秀的 Rubric 必须能清晰地指导评估员去考察：**系统推荐的商户是否精准/优质/合规、推荐列表的信息是否丰富、是否能有效辅助用户决策等。**

# Task

我将为你提供一个原始的【用户Query】，以及针对该 Query 生成的【Rubric A】和【Rubric B】。

请你仔细阅读两份 Rubric，严格按照下方的评估指标与打分锚点，对它们进行深度对比（1-9分制），并选出最终的胜出者。

# 🎯 Evaluation Metrics & Scoring Anchors (评估指标与打分锚点)

**1. 意图穿透力 (Intent Depth & Alignment) - 权重 30%**

- 考察点：Rubric 是否精准捕捉了 Query 的显式与隐式诉求？是否洞察到了该 Query 下特有的隐性痛点（如：特定人群门槛、防踩雷山寨店、老字号诉求等）？

- **[7-9分] 深刻洞察**：完全看透了用户背后的真实担忧，精准提炼了该 Query 特有的业务痛点，甚至前瞻性地考虑到了长尾或异常情况（如错别字纠错、闭店兜底等）。

- **[4-6分] 常规理解**：准确理解了用户的字面意图和基础诉求，但缺乏对深层隐性痛点或特定业务场景的深度挖掘。

- **[1-3分] 肤浅/偏差**：只做了机械的字面翻译，意图理解肤浅，甚至存在严重的语义收敛偏差（如将宽泛意图死锁在单一场景）。

**2. 面向【纯文本回答】的判分实操性 (Actionability for Text Evaluation) - 权重 40%**

- 考察点：Good/Bad Case 是否极度具象？是否能清晰指导下游评估员仅通过阅读"纯文本"就能评判好坏？

- **[7-9分] 极度可落地**：标准极度清晰，Good/Bad Case 紧扣纯文本推荐列表的质量（如明确指出推荐了何种劣质商户必须扣分），评估员可直接"按图索骥"。

- **[4-6分] 尚可指导**：有一定的指导性，但部分描述偏向主观（如"回答得不好"），或包含少量"正确的废话"。

- **[1-3分] 无法实操**：充斥着放之四海而皆准的废话，或者**包含了无法落地的标准（如要求评估员去核实商家的实时物理库存/排队状态，或要求系统展示前端UI卡片/按钮）**，毫无实操价值。

**3. 维度正交性与逻辑结构 (MECE & Structure) - 权重 30%**

- 考察点：挑选的维度之间是否存在严重的语义重叠（缝合怪）？维度的拆解是否专业合理？

- **[7-9分] 逻辑严密**：维度相互独立、完全穷尽（符合 MECE 原则），逻辑解耦极其清晰，一个错误只对应一个维度的扣分。

- **[4-6分] 轻微瑕疵**：整体结构合理，但存在个别维度之间的轻微语义交叉，或维度拆解略显细碎/臃肿。

- **[1-3分] 结构崩塌**：存在严重的语义重复（导致同一错误被重复扣分），或维度过多导致重点失焦，或维度过少遗漏了关键信息。

# ⚠️ 评估准则 (Strict Guidelines)

1. **严惩"正确的废话"**：如果某份 Rubric 的标准放之四海而皆准（放在其他 Query 下也能用，没有带入当前 Query 的具体语境），必须在"实操性"上给予严厉扣分！

2. **严惩"无法落地的幻觉标准"**：如果 Rubric 提出了脱离大模型纯文本评估范畴的要求（例如：要求一键直达按钮、要求高清实拍图、要求查验实时售罄状态等），必须指出其不切实际，并予以扣分！

3. **强制引用证据**：在撰写对比理由时，必须引用 Rubric A 或 B 中的具体原文片段作为证据。

# Output Format (严格输出 JSON，不要输出任何 Markdown 标记或多余文字)

{{

  "evaluation_reasoning": {{

    "critical_flaws_analysis": "【挑刺】分别指出 Rubric A 和 Rubric B 存在的最大缺点（如：是否包含正确的废话、是否包含无法落地的UI/物理状态要求、是否维度重叠，必须引用原文）。",

    "intent_depth_comparison": "【对比】哪份 Rubric 在意图穿透力上更好？为什么？（必须引用原文证明）。",

    "actionability_comparison": "【对比】哪份 Rubric 更好地指导了对纯文本推荐列表的评估？Good/Bad Case 谁更具象、更可落地？"

  }},

  "scores": {{

    "rubric_A": {{

      "intent_depth": 0,

      "actionability": 0,

      "mece_structure": 0,

      "total_score": 0

    }},

    "rubric_B": {{

      "intent_depth": 0,

      "actionability": 0,

      "mece_structure": 0,

      "total_score": 0

    }}

  }},

  "final_decision": "Rubric A | Rubric B | Tie"

}}

⚠️ total_score 计算规则：intent_depth × 0.3 + actionability × 0.4 + mece_structure × 0.3，保留一位小数。final_decision 必须严格依据 total_score 的高低得出，不得凭感觉主观判断。

# Input

原始用户Query：【{query}】

====================

【Rubric A】

{rubric_A_json_str}

====================

【Rubric B】

{rubric_B_json_str}"""


# ==================== 数据加载 ====================

def _normalize_rubric_record(rec: dict) -> dict:
    """
    统一记录格式：
    - 若记录已有 rubric_dimensions，直接返回。
    - 若记录只有 checklist_questions（TICK Step-1 输出），
      将每条 checklist 转换为 rubric_dimensions 的占位维度，
      供 LLM 对比时展示。
    """
    if rec.get("rubric_dimensions"):
        return rec
    checklist = rec.get("checklist_questions", [])
    if checklist:
        rec = dict(rec)  # 浅拷贝，不修改原始数据
        rec["intent_analysis"] = "（由 Checklist Questions 表示，无独立 intent_analysis）"
        rec["rubric_dimensions"] = [
            {
                "dimension_name": item.get("focus", f"维度{item.get('id', i+1)}"),
                "good_response_criteria": item.get("question", ""),
                "bad_response_criteria": "",
                "source_checklist_ids": [item.get("id", "")],
            }
            for i, item in enumerate(checklist)
        ]
    return rec


def load_rubric_index(filepath: str) -> dict[str, dict]:
    """加载 rubric 文件，以 query_id 为 key 建立索引。兼容 checklist-only 格式。"""
    with open(filepath, "r", encoding="utf-8") as f:
        records: list[dict] = json.load(f)
    return {
        rec["query_id"]: _normalize_rubric_record(rec)
        for rec in records
        if rec.get("query_id")
    }


# ==================== LLM 调用封装 ====================

class RubricComparator:
    """调用大模型对两份 Rubric 进行对比评估"""

    def __init__(
        self,
        base_url: str = "",
        model: str = "gpt-4.1",
        temperature: float = 0.3,
        max_tokens: int = 4096,
        retries: int = 3,
    ):
        self.base_url = base_url
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.retries = retries

    def compare(
        self,
        query: str,
        slot_a: dict,
        slot_b: dict,
    ) -> dict | None:
        """
        将 slot_a / slot_b 作为 Rubric A / Rubric B 送入 LLM 进行对比。
        调用方负责随机决定 slot_a、slot_b 对应的实际来源。
        """
        def _rubric_payload(rec: dict) -> str:
            # 若有原始 checklist_questions 且无 rubric_dimensions，直接展示 checklist
            if rec.get("checklist_questions") and not rec.get("rubric_dimensions"):
                return json.dumps(
                    {"checklist_questions": rec["checklist_questions"]},
                    ensure_ascii=False,
                    indent=2,
                )
            return json.dumps(
                {
                    "intent_analysis": rec.get("intent_analysis", ""),
                    "rubric_dimensions": rec.get("rubric_dimensions", []),
                },
                ensure_ascii=False,
                indent=2,
            )

        user_content = USER_TEMPLATE.format(
            query=query,
            rubric_A_json_str=_rubric_payload(slot_a),
            rubric_B_json_str=_rubric_payload(slot_b),
        )

        for attempt in range(1, self.retries + 1):
            try:
                api_key = pick_api_key()
                client = OpenAI(api_key=api_key, base_url=self.base_url)
                response = client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": user_content},
                    ],
                    temperature=self.temperature,
                    max_tokens=self.max_tokens,
                )
                raw = response.choices[0].message.content
                result = self._safe_extract_json(raw)
                if result:
                    return result
                _logger.warning(
                    f"[第{attempt}次] JSON解析失败，query='{query[:30]}', 原始: {raw[:200]}"
                )
            except Exception as e:
                _logger.warning(f"[第{attempt}/{self.retries}次] 调用失败: {e}")
                if attempt < self.retries:
                    time.sleep(5)

        _logger.error(f"❌ query='{query[:30]}' 彻底失败，已放弃")
        return None

    @staticmethod
    def _safe_extract_json(text: str) -> dict | None:
        text = text.strip()
        text = re.sub(r"^```(?:json)?\s*\n?", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\n?```\s*$", "", text, flags=re.IGNORECASE)
        text = text.strip()
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            match = re.search(r"\{.*\}", text, re.DOTALL)
            if match:
                try:
                    return json.loads(match.group(0))
                except json.JSONDecodeError:
                    pass
        return None


# ==================== 并发处理（含位置随机化）====================

def process_single(
    query_id: str,
    rec_a: dict,   # source_a (rubric_output)
    rec_b: dict,   # source_b (rubric_idea_output)
    comparator: RubricComparator,
) -> dict:
    """
    随机决定哪份 rubric 放 slot-A、哪份放 slot-B，以消除位置偏差。
    结果中记录 swapped 标志，并将 LLM 输出的分数统一映射回
    source_a / source_b 标签。
    """
    query      = rec_a.get("query", "")
    first_cate = rec_a.get("first_cate", "")

    # ---- 随机 swap ----
    swapped = random.random() < 0.5
    if swapped:
        slot_a, slot_b = rec_b, rec_a   # source_b -> slot A; source_a -> slot B
    else:
        slot_a, slot_b = rec_a, rec_b   # source_a -> slot A; source_b -> slot B

    llm_result = comparator.compare(query=query, slot_a=slot_a, slot_b=slot_b)

    if llm_result is None:
        return {
            "query_id":   query_id,
            "query":      query,
            "first_cate": first_cate,
            "success":    False,
            "swapped":    swapped,
            "llm_result": None,
        }

    # ---- 直接使用 LLM 输出的分数（含 total_score，由模型按权重计算） ----
    scores = llm_result.get("scores", {})
    slot_a_scores = dict(scores.get("rubric_A", {}))
    slot_b_scores = dict(scores.get("rubric_B", {}))

    if swapped:
        # slot A = source_b，slot B = source_a
        source_a_scores = slot_b_scores
        source_b_scores = slot_a_scores
    else:
        source_a_scores = slot_a_scores
        source_b_scores = slot_b_scores

    # final_decision 也要反映实际来源
    raw_decision = llm_result.get("final_decision", "")
    if raw_decision == "Rubric A":
        winner = "source_b" if swapped else "source_a"
    elif raw_decision == "Rubric B":
        winner = "source_a" if swapped else "source_b"
    else:
        winner = "tie"

    return {
        "query_id":       query_id,
        "query":          query,
        "first_cate":     first_cate,
        "success":        True,
        "swapped":        swapped,
        # 原始 LLM 输出（供溯源）
        "llm_result":     llm_result,
        # 还原后的结果
        "source_a_scores": source_a_scores,
        "source_b_scores": source_b_scores,
        "winner":          winner,
        "evaluation_reasoning": llm_result.get("evaluation_reasoning", {}),
    }


# ==================== 保存详情 ====================

def _flatten_record(record: dict) -> dict:
    """压平为最终 detail JSON 格式。"""
    return {
        "query_id":          record.get("query_id", ""),
        "query":             record.get("query", ""),
        "first_cate":        record.get("first_cate", ""),
        "swapped":           record.get("swapped", False),
        "winner":            record.get("winner", ""),
        "source_a_scores":   record.get("source_a_scores", {}),
        "source_b_scores":   record.get("source_b_scores", {}),
        "evaluation_reasoning": record.get("evaluation_reasoning", {}),
    }


def _save_detail(
    output_file: str,
    results: list[dict],
    original_ids: list[str],
) -> None:
    order_map = {qid: idx for idx, qid in enumerate(original_ids)}
    sorted_results = sorted(
        results,
        key=lambda r: order_map.get(r.get("query_id", ""), float("inf")),
    )
    flattened = [
        _flatten_record(r)
        for r in sorted_results
        if r.get("success")
    ]
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(flattened, f, ensure_ascii=False, indent=2)


# ==================== 报告生成 ====================

_SCORE_FIELDS = ("intent_depth", "actionability", "mece_structure", "total_score")
_SCORE_LABELS = {
    "intent_depth":   "意图穿透力 (Intent Depth)",
    "actionability":  "判分实操性 (Actionability)",
    "mece_structure": "维度正交性 (MECE Structure)",
    "total_score":    "综合总分 (Total Score)",
}


def _calc_stats(records: list[dict]) -> dict:
    """计算一组记录的汇总统计。"""
    n = len(records)
    if n == 0:
        return {}

    win_a = sum(1 for r in records if r["winner"] == "source_a")
    win_b = sum(1 for r in records if r["winner"] == "source_b")
    tie   = sum(1 for r in records if r["winner"] == "tie")

    avg_a: dict[str, float] = {}
    avg_b: dict[str, float] = {}
    avg_diff: dict[str, float] = {}

    for field in _SCORE_FIELDS:
        vals_a = [r["source_a_scores"].get(field, 0) for r in records]
        vals_b = [r["source_b_scores"].get(field, 0) for r in records]
        avg_a[field]    = sum(vals_a) / n
        avg_b[field]    = sum(vals_b) / n
        avg_diff[field] = avg_a[field] - avg_b[field]   # 正 = source_a 更高

    return {
        "n":       n,
        "win_a":   win_a,
        "win_b":   win_b,
        "tie":     tie,
        "avg_a":   avg_a,
        "avg_b":   avg_b,
        "avg_diff": avg_diff,
    }


def _winner_label(diff: float) -> str:
    if diff > 0.05:
        return "**source_a（纯Query版）领先**"
    elif diff < -0.05:
        return "**source_b（含辅助信息版）领先**"
    else:
        return "**基本持平**"


def generate_report(detail_file: str, report_file: str) -> None:
    """读取 detail JSON，生成 Markdown 分析报告。"""
    with open(detail_file, "r", encoding="utf-8") as f:
        records: list[dict] = json.load(f)

    # 过滤掉缺失分数的记录
    valid = [
        r for r in records
        if r.get("source_a_scores") and r.get("source_b_scores")
    ]

    overall = _calc_stats(valid)

    # 按 first_cate 分组
    cate_groups: dict[str, list[dict]] = collections.defaultdict(list)
    for r in valid:
        cate_groups[r.get("first_cate") or "未知"].append(r)

    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    lines: list[str] = []

    # ---- 标题 ----
    lines += [
        "# Rubric 质量对比分析报告",
        "",
        f"> 生成时间：{now_str}  ",
        f"> 评估总条数（有效）：{overall.get('n', 0)}  ",
        "> **source_a**：`rubric_output.json`（纯 Query 版）  ",
        "> **source_b**：`rubric_idea_output.json`（含辅助信息版）  ",
        "> 注：每条 query 送入 LLM 时随机交换 A/B 位置以消除位置偏差，最终得分已还原至实际来源。",
        "",
        "---",
        "",
    ]

    # ---- 1. 总体结果 ----
    lines += [
        "## 1. 总体胜负统计",
        "",
    ]
    if overall:
        n = overall["n"]
        wa, wb, ti = overall["win_a"], overall["win_b"], overall["tie"]
        lines += [
            f"| 指标 | source_a | source_b | 平局 |",
            f"|------|----------|----------|------|",
            f"| 胜出条数 | {wa} ({wa/n*100:.1f}%) | {wb} ({wb/n*100:.1f}%) | {ti} ({ti/n*100:.1f}%) |",
            "",
        ]

        # 主胜者判断
        if wa > wb:
            overall_winner = f"source_a 以 **{wa}:{wb}** 胜出（胜率差 {(wa-wb)/n*100:.1f}%）"
        elif wb > wa:
            overall_winner = f"source_b 以 **{wb}:{wa}** 胜出（胜率差 {(wb-wa)/n*100:.1f}%）"
        else:
            overall_winner = "两者**完全平局**"
        lines += [f"**总体结论**：{overall_winner}", ""]

    # ---- 2. 各维度平均分对比 ----
    lines += [
        "## 2. 各维度平均分对比",
        "",
        "| 维度 | source_a 均分 | source_b 均分 | 差值 (A−B) | 领先方 |",
        "|------|--------------|--------------|------------|--------|",
    ]
    if overall:
        for field in _SCORE_FIELDS:
            a_val  = overall["avg_a"][field]
            b_val  = overall["avg_b"][field]
            diff   = overall["avg_diff"][field]
            leader = "source_a" if diff > 0.05 else ("source_b" if diff < -0.05 else "持平")
            lines.append(
                f"| {_SCORE_LABELS[field]} | {a_val:.3f} | {b_val:.3f} | "
                f"{diff:+.3f} | {leader} |"
            )
    lines += ["", ""]

    # ---- 3. 按 first_cate 分类统计 ----
    lines += [
        "## 3. 分类目（first_cate）详细统计",
        "",
        "| 类目 | 样本数 | source_a 胜 | source_b 胜 | 平局 | "
        "总分均值 A | 总分均值 B | 差值 (A−B) | 结论 |",
        "|------|--------|-------------|-------------|------|"
        "-----------|-----------|------------|------|",
    ]

    cate_stats_list = []
    for cate, recs in sorted(cate_groups.items()):
        st = _calc_stats(recs)
        cate_stats_list.append((cate, st))
        n  = st["n"]
        wa = st["win_a"]
        wb = st["win_b"]
        ti = st["tie"]
        a_total = st["avg_a"]["total_score"]
        b_total = st["avg_b"]["total_score"]
        diff    = st["avg_diff"]["total_score"]
        conclusion = _winner_label(diff)
        lines.append(
            f"| {cate} | {n} | {wa} ({wa/n*100:.0f}%) | {wb} ({wb/n*100:.0f}%) | "
            f"{ti} ({ti/n*100:.0f}%) | {a_total:.3f} | {b_total:.3f} | "
            f"{diff:+.3f} | {conclusion} |"
        )
    lines += ["", ""]

    # ---- 4. 各类目各维度明细 ----
    lines += [
        "## 4. 各类目分维度均分明细",
        "",
    ]
    for cate, st in cate_stats_list:
        lines += [f"### {cate}（n={st['n']}）", ""]
        lines += [
            "| 维度 | source_a | source_b | 差值 (A−B) |",
            "|------|----------|----------|------------|",
        ]
        for field in _SCORE_FIELDS:
            a_val = st["avg_a"][field]
            b_val = st["avg_b"][field]
            diff  = st["avg_diff"][field]
            lines.append(
                f"| {_SCORE_LABELS[field]} | {a_val:.3f} | {b_val:.3f} | {diff:+.3f} |"
            )
        lines += [""]

    # ---- 5. 综合结论 ----
    lines += [
        "## 5. 综合结论",
        "",
    ]
    if overall:
        total_diff = overall["avg_diff"]["total_score"]
        intent_diff = overall["avg_diff"]["intent_depth"]
        action_diff = overall["avg_diff"]["actionability"]
        mece_diff   = overall["avg_diff"]["mece_structure"]

        leader_total  = _winner_label(total_diff)
        leader_intent = _winner_label(intent_diff)
        leader_action = _winner_label(action_diff)
        leader_mece   = _winner_label(mece_diff)

        lines += [
            f"- **综合总分**：source_a 均分 {overall['avg_a']['total_score']:.3f}，"
            f"source_b 均分 {overall['avg_b']['total_score']:.3f}，"
            f"差值 {total_diff:+.3f}，{leader_total}。",
            f"- **意图穿透力**：差值 {intent_diff:+.3f}，{leader_intent}。",
            f"- **判分实操性**：差值 {action_diff:+.3f}，{leader_action}。",
            f"- **维度正交性**：差值 {mece_diff:+.3f}，{leader_mece}。",
            "",
            "> 位置偏差说明：本次评估对每条 query 随机交换两份 Rubric 送入 LLM 的顺序，"
            f"其中 {sum(1 for r in valid if r.get('swapped')) } 条发生了交换（"
            f"占比 {sum(1 for r in valid if r.get('swapped'))/len(valid)*100:.1f}%）"
            f"，确保结论不受位置偏差影响。",
        ]

    lines.append("")

    with open(report_file, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    _logger.info(f"📄 分析报告已保存至: {report_file}")


# ==================== 主流程 ====================

def run(
    source_a_file: str = SOURCE_A_FILE,
    source_b_file: str = SOURCE_B_FILE,
    detail_file: str   = DETAIL_FILE,
    report_file: str   = REPORT_FILE,
    base_url: str      = "",
    model: str         = "",
    temperature: float = 0.0,
    max_tokens: int    = 8192,
    workers: int       = 8,
    retries: int       = 20,
    max_samples: int   = 0,
    sample_ids_file: str = SAMPLE_IDS_FILE,
):
    # 加载两份 rubric
    _logger.info(f"加载 source_a: {source_a_file}")
    index_a = load_rubric_index(source_a_file)
    _logger.info(f"加载 source_b: {source_b_file}")
    index_b = load_rubric_index(source_b_file)

    # 取两份文件的交集 query_id，保留 source_a 文件的原始顺序
    with open(source_a_file, "r", encoding="utf-8") as f:
        source_a_list: list[dict] = json.load(f)
    all_ids = [r["query_id"] for r in source_a_list if r.get("query_id") in index_b]

    # 若指定了 600 条白名单文件，则只保留白名单内的 ID（保持原始顺序）
    if sample_ids_file:
        _logger.info(f"加载 ID 白名单: {sample_ids_file}")
        with open(sample_ids_file, "r", encoding="utf-8") as f:
            whitelist = set(json.load(f).keys())
        all_ids = [qid for qid in all_ids if qid in whitelist]
        _logger.info(f"白名单过滤后: {len(all_ids)} 条")

    if max_samples > 0:
        all_ids = all_ids[:max_samples]
    _logger.info(f"共 {len(all_ids)} 条待处理（A∩B 交集）")

    # 断点续传
    existing_results: dict[str, dict] = {}
    if os.path.exists(detail_file):
        try:
            with open(detail_file, "r", encoding="utf-8") as f:
                existing_list = json.load(f)
            for rec in existing_list:
                qid = rec.get("query_id")
                if qid:
                    existing_results[qid] = {
                        "query_id":    qid,
                        "query":       rec.get("query", ""),
                        "first_cate":  rec.get("first_cate", ""),
                        "success":     True,
                        "swapped":     rec.get("swapped", False),
                        "winner":      rec.get("winner", ""),
                        "source_a_scores": rec.get("source_a_scores", {}),
                        "source_b_scores": rec.get("source_b_scores", {}),
                        "evaluation_reasoning": rec.get("evaluation_reasoning", {}),
                        "llm_result":  None,   # 已落盘，不需要再保留
                    }
            _logger.info(f"断点续传：已找到 {len(existing_results)} 条成功记录，跳过重复处理")
        except Exception as e:
            _logger.warning(f"读取已有结果失败，将从头开始: {e}")

    ids_to_process = [qid for qid in all_ids if qid not in existing_results]
    _logger.info(f"实际需要处理: {len(ids_to_process)} 条")

    comparator = RubricComparator(
        base_url=base_url,
        model=model,
        temperature=temperature,
        max_tokens=max_tokens,
        retries=retries,
    )

    new_results: list[dict] = []
    t_start = time.time()

    with ThreadPoolExecutor(max_workers=workers) as executor:
        future_to_id = {
            executor.submit(
                process_single,
                qid,
                index_a[qid],
                index_b[qid],
                comparator,
            ): qid
            for qid in ids_to_process
        }

        for i, future in enumerate(as_completed(future_to_id), 1):
            qid = future_to_id[future]
            try:
                res = future.result()
                new_results.append(res)
            except Exception as e:
                _logger.error(f"❌ query_id={qid} 处理异常: {e}")
                new_results.append({
                    "query_id":   qid,
                    "query":      index_a[qid].get("query", ""),
                    "first_cate": index_a[qid].get("first_cate", ""),
                    "success":    False,
                    "swapped":    False,
                    "llm_result": None,
                    "error":      str(e),
                })

            if i % 50 == 0 or i == len(ids_to_process):
                elapsed = time.time() - t_start
                success_count = sum(1 for r in new_results if r.get("success"))
                _logger.info(
                    f"进度: {i}/{len(ids_to_process)} | 成功: {success_count} | 耗时: {elapsed:.1f}s"
                )
                _save_detail(
                    detail_file,
                    list(existing_results.values()) + new_results,
                    all_ids,
                )

    all_results = list(existing_results.values()) + new_results
    _save_detail(detail_file, all_results, all_ids)

    total_elapsed = time.time() - t_start
    success_count = sum(1 for r in all_results if r.get("success"))

    # 胜负统计
    winners = [r.get("winner", "") for r in all_results if r.get("success")]
    win_a = winners.count("source_a")
    win_b = winners.count("source_b")
    tie   = winners.count("tie")

    _logger.info(
        f"✅ 完成！总计: {len(all_results)} | 成功: {success_count} | 耗时: {total_elapsed:.1f}s"
    )
    _logger.info(f"📊 胜负统计 — source_a 胜: {win_a} | source_b 胜: {win_b} | 平局: {tie}")
    _logger.info(f"详情已保存至: {detail_file}")

    # 生成 Markdown 报告
    generate_report(detail_file, report_file)


# ==================== 主入口 ====================

def main():
    parser = argparse.ArgumentParser(description="Rubric 双盲对比评估器（消除位置偏差版）")
    parser.add_argument(
        "--source_a",
        type=str,
        default=SOURCE_A_FILE,
        help="source_a 文件路径（rubric_output.json，纯 Query 版）",
    )
    parser.add_argument(
        "--source_b",
        type=str,
        default=SOURCE_B_FILE,
        help="source_b 文件路径（rubric_idea_output.json，含辅助信息版）",
    )
    parser.add_argument(
        "--detail_output",
        type=str,
        default=DETAIL_FILE,
        help="逐条对比详情 JSON 输出路径",
    )
    parser.add_argument(
        "--report_output",
        type=str,
        default=REPORT_FILE,
        help="汇总分析报告 Markdown 输出路径",
    )
    parser.add_argument(
        "--api_key",
        type=str,
        default=None,
        help="（可选）指定单个 API Key",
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
    parser.add_argument("--temperature", type=float, default=0.0, help="温度参数")
    parser.add_argument("--max_tokens",  type=int,   default=8192, help="最大 token 数")
    parser.add_argument("--workers",     type=int,   default=8,    help="并发线程数")
    parser.add_argument("--retries",     type=int,   default=20,    help="失败重试次数")
    parser.add_argument(
        "--max_samples",
        type=int,
        default=0,
        help="最多处理多少条（0 表示全部）",
    )
    parser.add_argument(
        "--sample_ids_file",
        type=str,
        default=SAMPLE_IDS_FILE,
        help=f"（可选）指定 ID 白名单 JSON 文件路径，只处理其中的 query_id（默认: {SAMPLE_IDS_FILE}，传空字符串表示不过滤）",
    )

    args = parser.parse_args()

    if args.api_key:
        global API_KEYS
        API_KEYS = [args.api_key]

    run(
        source_a_file=args.source_a,
        source_b_file=args.source_b,
        detail_file=args.detail_output,
        report_file=args.report_output,
        base_url=args.base_url,
        model=args.model,
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        workers=args.workers,
        retries=args.retries,
        max_samples=args.max_samples,
        sample_ids_file=args.sample_ids_file,
    )


if __name__ == "__main__":
    main()
