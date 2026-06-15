import json
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import cohen_kappa_score, confusion_matrix


def load_json_data(file_path):
    """Load JSON array or JSONL file (compatible with both formats)"""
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
        print(f"Failed to read file {file_path}: {e}")
    return data


def normalize_winner(winner_str):
    """Normalize winner label, handling possible format differences"""
    if not winner_str:
        return "Tie"
    winner_str = str(winner_str).strip().lower()
    if "answer_A" in winner_str:
        return "answer_A"
    elif "answer_B" in winner_str:
        return "answer_B"
    else:
        return "Tie"  # includes "tie", etc.


def normalize_judge_scores(evaluation: dict):
    """
    Normalize LLM Judge's total_score to [0, 1].
    Normalization formula: score / (number_of_dimensions * 5)
    where each dimension has a maximum score of 5.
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
    # 1. Load data
    golden_data = load_json_data(golden_file)
    judge_data = load_json_data(judge_file)

    # 2. Build Golden dictionary (keyed by query)
    golden_dict = {}
    for item in golden_data:
        query = item.get("query")
        winner = item.get("winner")
        score_answer_A = item.get("score_answer_A")
        score_answer_B = item.get("score_answer_B")
        if query and winner is not None:
            golden_dict[query] = {
                "winner": normalize_winner(winner),
                "score_answer_A": score_answer_A,
                "score_answer_B": score_answer_B,
                # Golden score margin (already in [0, 1] range)
                "margin": (score_answer_A or 0) - (score_answer_B or 0),
            }

    # 3. Align data and extract labels
    y_golden_winner = []
    y_judge_winner = []

    golden_margins = []   # Golden score margin list
    judge_margins = []    # Judge normalized score margin list

    matched_queries = 0
    skipped_queries = 0

    for item in judge_data:
        query = item.get("query")
        
        # Check if LLM scoring succeeded
        if not item.get("success", False) or "evaluation" not in item or item["evaluation"] is None:
            skipped_queries += 1
            continue
            
        evaluation = item["evaluation"]

        # Extract LLM judgment result
        try:
            judge_winner = evaluation["summary"]["winner"]
            judge_winner_norm = normalize_winner(judge_winner)
        except KeyError:
            skipped_queries += 1
            continue

        # Only add to comparison list if the query is found in Golden
        if query not in golden_dict:
            continue

        gd = golden_dict[query]

        # -- Win/loss labels --
        y_golden_winner.append(gd["winner"])
        y_judge_winner.append(judge_winner_norm)

        # -- Score margins --
        golden_margins.append(gd["margin"])

        norm_answer_A, norm_answer_B = normalize_judge_scores(evaluation)
        judge_margins.append(norm_answer_A - norm_answer_B)

        matched_queries += 1

    # 4. Compute evaluation metrics
    if matched_queries == 0:
        print("❌ No matching queries found. Please check file format or query field consistency.")
        return

    # ========== Win/loss consistency (original logic) ==========
    exact_matches = sum(1 for g, j in zip(y_golden_winner, y_judge_winner) if g == j)
    accuracy = exact_matches / matched_queries
    labels = ["answer_A", "answer_B", "Tie"]
    kappa = cohen_kappa_score(y_golden_winner, y_judge_winner, labels=labels)

    # ========== Score margin correlation ==========
    pearson_r, pearson_p = pearsonr(golden_margins, judge_margins)
    spearman_r, spearman_p = spearmanr(golden_margins, judge_margins)

    # ========== Print report ==========
    print("=" * 60)
    print("🏆 Consistency Evaluation Report (Alignment Report)")
    print("=" * 60)
    print(f"Total matched queries : {matched_queries}")
    print(f"Skipped invalid/failed queries : {skipped_queries}")
    
    print()
    print("─" * 60)
    print("📊 [Part 1] Win/Loss Agreement")
    print("─" * 60)
    print(f"  ✅ Accuracy (Exact Match) : {accuracy:.2%} ({exact_matches}/{matched_queries})")
    print(f"  📈 Cohen's Kappa          : {kappa:.4f}")
    print()
    print("  Confusion Matrix:")
    print(f"  {'':<10} | Judge: answer_A | Judge: answer_B | Judge: Tie |")
    print("  " + "-" * 53)
    cm = confusion_matrix(y_golden_winner, y_judge_winner, labels=labels)
    for i, label in enumerate(labels):
        print(f"  Gold: {label:<4} | {cm[i][0]:<11} | {cm[i][1]:<11} | {cm[i][2]:<10} |")

    print()
    print("─" * 60)
    print("📐 [Part 2] Score Margin Correlation")
    print("─" * 60)
    print("  Note: Golden margin = (score_answer_A - score_answer_B), in [-1, 1]")
    print("        Judge margin  = (norm_answer_A_total - norm_answer_B_total), normalized to [-1, 1]")
    print(f"        Normalization: total_score / (num_dimensions * 5)")
    print()
    print(f"  🔵 Pearson  r  : {pearson_r:+.4f}   (p = {pearson_p:.4f})")
    print(f"  🟠 Spearman ρ  : {spearman_r:+.4f}   (p = {spearman_p:.4f})")

    # Interpretation
    def interpret(r):
        r = abs(r)
        if r >= 0.7:   return "Strong correlation 🟢"
        elif r >= 0.4: return "Moderate correlation 🟡"
        elif r >= 0.2: return "Weak correlation 🟠"
        else:          return "Almost no correlation 🔴"

    print(f"  Pearson  interpretation : {interpret(pearson_r)}")
    print(f"  Spearman interpretation : {interpret(spearman_r)}")
    print("=" * 60)


# ==========================================
# Run script
# ==========================================
if __name__ == "__main__":
    GOLDEN_FILE = ""
    JUDGE_FILE = ""
    calculate_consistency(GOLDEN_FILE, JUDGE_FILE)
