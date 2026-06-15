import json
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import cohen_kappa_score, confusion_matrix


def load_json_data(file_path):
    """兼容加载 JSON 数组或 JSONL 文件"""
    data = []
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read().strip()
            if content.startswith('['):
                data = json.loads(content)
            else:
                for line in content.split('\n'):
                    if line.strip():
                        data.append(json.loads(line))
    except Exception as e:
        print(f"读取文件 {file_path} 失败: {e}")
    return data


def normalize_winner(winner_str):
    """标准化胜出者标签，处理可能的格式差异"""
    if not winner_str:
        return "Tie"
    winner_str = str(winner_str).strip().lower()
    if "answer_A" in winner_str:
        return "answer_A"
    elif "answer_B" in winner_str:
        return "answer_B"
    else:
        return "Tie"  # 包括 "tie", "平局", 等情况


def normalize_judge_scores(evaluation: dict):
    """
    将 LLM Judge 的 total_score 归一化到 [0, 1]。
    归一化公式：score / (维度数量 × 5)
    其中每个维度满分为 5 分。
    """
    dims = evaluation.get("dimension_evaluations", [])
    n_dims = len(dims) if dims else 1
    max_score = n_dims * 5

    summary = evaluation.get("summary", {})
    raw_answer_A = summary.get("total_score_answer_A", 0) or 0
    raw_answer_B = summary.get("total_score_answer_B", 0) or 0

    norm_answer_A = raw_answer_A / max_score
    norm_answer_B = raw_answer_B / max_score
    return norm_answer_A, norm_answer_B


def calculate_consistency(golden_file, judge_file):
    # 1. 加载数据
    golden_data = load_json_data(golden_file)
    judge_data = load_json_data(judge_file)

    # 2. 构建 Golden 字典 (以 query 为 key)
    golden_dict = {}
    for item in golden_data:
        query = item.get("query")
        winner = item.get("得分高者")
        score_answer_A = item.get("answer_A得分")
        score_answer_B = item.get("answer_B得分")
        if query and winner is not None:
            golden_dict[query] = {
                "winner": normalize_winner(winner),
                "score_answer_A": score_answer_A,
                "score_answer_B": score_answer_B,
                # Golden 分差（已在 0~1 区间）
                "margin": (score_answer_A or 0) - (score_answer_B or 0),
            }

    # 3. 对齐数据并提取标签
    y_golden_winner = []
    y_judge_winner = []

    golden_margins = []   # Golden 分差列表
    judge_margins = []    # Judge 归一化分差列表

    matched_queries = 0
    skipped_queries = 0

    for item in judge_data:
        query = item.get("query")
        
        # 检查大模型打分是否成功
        if not item.get("success", False) or "evaluation" not in item or item["evaluation"] is None:
            skipped_queries += 1
            continue
            
        evaluation = item["evaluation"]

        # 提取大模型的判定结果
        try:
            judge_winner = evaluation["summary"]["winner"]
            judge_winner_norm = normalize_winner(judge_winner)
        except KeyError:
            skipped_queries += 1
            continue

        # 如果在 Golden 中找到了对应的 query，则加入对比列表
        if query not in golden_dict:
            continue

        gd = golden_dict[query]

        # —— 胜负标签 ——
        y_golden_winner.append(gd["winner"])
        y_judge_winner.append(judge_winner_norm)

        # —— 分差 ——
        golden_margins.append(gd["margin"])

        norm_answer_A, norm_answer_B = normalize_judge_scores(evaluation)
        judge_margins.append(norm_answer_A - norm_answer_B)

        matched_queries += 1

    # 4. 计算评估指标
    if matched_queries == 0:
        print("❌ 没有找到匹配的 Query，请检查文件格式或 Query 字段是否一致。")
        return

    # ========== 胜负一致率（保留原有逻辑）==========
    exact_matches = sum(1 for g, j in zip(y_golden_winner, y_judge_winner) if g == j)
    accuracy = exact_matches / matched_queries
    labels = ["answer_A", "answer_B", "Tie"]
    kappa = cohen_kappa_score(y_golden_winner, y_judge_winner, labels=labels)

    # ========== 分差相关性（Score Margin Correlation）==========
    pearson_r, pearson_p = pearsonr(golden_margins, judge_margins)
    spearman_r, spearman_p = spearmanr(golden_margins, judge_margins)

    # ========== 打印报告 ==========
    print("=" * 60)
    print("🏆 一致性评估报告 (Alignment Report)")
    print("=" * 60)
    print(f"总计匹配 Query 数量 : {matched_queries}")
    print(f"跳过无效/失败 Query : {skipped_queries}")
    
    print()
    print("─" * 60)
    print("📊 [Part 1] 胜负判定一致性 (Win/Loss Agreement)")
    print("─" * 60)
    print(f"  ✅ 绝对一致率 (Accuracy) : {accuracy:.2%} ({exact_matches}/{matched_queries})")
    print(f"  📈 Cohen's Kappa 系数    : {kappa:.4f}")
    print()
    print("  混淆矩阵 (Confusion Matrix):")
    print(f"  {'':<10} | Judge: answer_A | Judge: answer_B | Judge: Tie |")
    print("  " + "-" * 53)
    cm = confusion_matrix(y_golden_winner, y_judge_winner, labels=labels)
    for i, label in enumerate(labels):
        print(f"  Gold: {label:<4} | {cm[i][0]:<11} | {cm[i][1]:<11} | {cm[i][2]:<10} |")

    print()
    print("─" * 60)
    print("📐 [Part 2] 分差相关性 (Score Margin Correlation)")
    print("─" * 60)
    print("  说明：Golden 分差 = (answer_A得分 - answer_B得分)，已在 [-1, 1] 区间")
    print("        Judge 分差  = (norm_answer_A总分 - norm_answer_B总分)，归一化至 [-1, 1] 区间")
    print(f"        归一化方式：total_score / (维度数 × 5)")
    print()
    print(f"  🔵 Pearson  相关系数 r  : {pearson_r:+.4f}   (p = {pearson_p:.4f})")
    print(f"  🟠 Spearman 相关系数 ρ  : {spearman_r:+.4f}   (p = {spearman_p:.4f})")

    # 解读
    def interpret(r):
        r = abs(r)
        if r >= 0.7:   return "强相关 🟢"
        elif r >= 0.4: return "中等相关 🟡"
        elif r >= 0.2: return "弱相关 🟠"
        else:          return "几乎无相关 🔴"

    print(f"  Pearson  解读 : {interpret(pearson_r)}")
    print(f"  Spearman 解读 : {interpret(spearman_r)}")
    print("=" * 60)


# ==========================================
# 🚀 运行脚本
# ==========================================
if __name__ == "__main__":
    GOLDEN_FILE = ""
    JUDGE_FILE = ""
    calculate_consistency(GOLDEN_FILE, JUDGE_FILE)
