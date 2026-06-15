"""
cluster_dimensions.py
~~~~~~~~~~~~~~~~~~~~~
对 common_dimension_texts 和 specific_dimension_texts 进行层次聚类，
并从每个簇中挑选距质心最近的代表文本。

规则:
  - 不预设簇数，改用余弦距离阈值控制粒度
  - distance_threshold=0.15 意味着只有余弦相似度 > 0.85 的文本才会被聚在一起
  - 使用 AgglomerativeClustering(metric='cosine', linkage='average')
  - 对每个簇计算质心（簇内向量均值后 L2 归一化），挑选余弦距离最近的文本作为代表

输出格式（JSON）:
  common_dimension_cluster.json / specific_dimension_cluster.json
      每个簇保留完整文本列表

  common_cluster_processed.json
      ["代表文本A", "代表文本B", ...]   # 每个簇一条

  specific_cluster_processed.json
      {
          "美食": ["代表文本A", "代表文本B", ...],
          "酒店": [...],
          ...
      }

使用方式:
  python cluster_dimensions.py
  python cluster_dimensions.py --distance_threshold 0.15 --data_dir /path/to/data
"""

import json
import os
import argparse

import numpy as np
from sklearn.cluster import AgglomerativeClustering

# ==================== 配置 ====================

DEFAULT_DATA_DIR = (
    ""
    "/rubric_generation/data"
)
# 余弦距离阈值：distance = 1 - cosine_similarity
# 0.15 → 只有相似度 > 85% 的文本才会被归入同一簇
DEFAULT_DISTANCE_THRESHOLD = 0.15

COMMON_TEXT_FILE = "common_dimension_texts.json"
SPECIFIC_TEXT_FILE = "specific_dimension_texts.json"
COMMON_EMB_FILE = "common_dimension_embeddings.npz"
SPECIFIC_EMB_FILE = "specific_dimension_embeddings.npz"
COMMON_OUTPUT = "common_dimension_cluster.json"
SPECIFIC_OUTPUT = "specific_dimension_cluster.json"
COMMON_PROCESSED_OUTPUT = "common_cluster_processed.json"
SPECIFIC_PROCESSED_OUTPUT = "specific_cluster_processed.json"


# ==================== 聚类核心函数 ====================

def agglomerative_cluster(
    embeddings: np.ndarray,
    texts: list,
    distance_threshold: float,
) -> tuple[dict, np.ndarray]:
    """
    用层次聚类（余弦距离 + average linkage）对文本分组。
    distance_threshold: 同簇内最大允许的余弦距离（= 1 - 余弦相似度）
    embeddings: (N, D) float32，已 L2 归一化

    返回:
        clusters: {簇id(str): [文本列表]}
        labels  : (N,) int，每条文本对应的簇编号
    """
    model = AgglomerativeClustering(
        n_clusters=None,
        distance_threshold=distance_threshold,
        metric="cosine",
        linkage="average",
    )
    labels = model.fit_predict(embeddings)
    n_clusters = int(labels.max()) + 1

    clusters: dict = {}
    for idx, label in enumerate(labels):
        key = str(label)
        clusters.setdefault(key, [])
        clusters[key].append(texts[idx])

    # 按簇编号排序
    clusters = {str(i): clusters[str(i)] for i in range(n_clusters) if str(i) in clusters}
    return clusters, labels


def pick_representatives(
    clusters: dict,
    labels: np.ndarray,
    embeddings: np.ndarray,
    texts: list,
) -> list:
    """
    对每个簇计算质心（L2 归一化均值），挑出余弦距离最近的文本作为代表。

    参数:
        clusters   : {簇id(str): [文本列表]}
        labels     : (N,) 每条文本对应的簇编号（与 texts/embeddings 行对齐）
        embeddings : (N, D) float32，已 L2 归一化
        texts      : 与 embeddings 行对齐的文本列表

    返回:
        representatives: 按簇编号排序的代表文本列表
    """
    text2idx = {t: i for i, t in enumerate(texts)}
    n_clusters = len(clusters)
    representatives = []

    for cluster_id in range(n_clusters):
        key = str(cluster_id)
        if key not in clusters:
            continue
        cluster_texts = clusters[key]

        if len(cluster_texts) == 1:
            representatives.append(cluster_texts[0])
            continue

        # 取该簇所有向量
        cluster_indices = [text2idx[t] for t in cluster_texts]
        cluster_embs = embeddings[cluster_indices]  # (k, D)

        # 质心 = 均值后 L2 归一化
        centroid = cluster_embs.mean(axis=0)
        norm = np.linalg.norm(centroid)
        if norm > 0:
            centroid = centroid / norm

        # 余弦相似度 = 点积（向量已归一化）
        sims = cluster_embs @ centroid  # (k,)
        best_local = int(np.argmax(sims))
        representatives.append(cluster_texts[best_local])

    return representatives


def group_to_clusters(
    texts: list,
    embeddings: np.ndarray,
    distance_threshold: float,
    label: str = "",
) -> tuple[dict, np.ndarray]:
    """
    统一入口：对任意数量的文本执行层次聚类。
    距离阈值决定粒度，无需预设簇数。

    返回:
        clusters: {簇id(str): [文本列表]}
        labels  : (N,) 簇编号数组
    """
    n = len(texts)
    if n == 1:
        return {"0": texts}, np.array([0])
    print(f"  [{label}] {n} 条，执行 AgglomerativeClustering(distance_threshold={distance_threshold})...")
    clusters, labels = agglomerative_cluster(embeddings, texts, distance_threshold)
    print(f"  [{label}] → {len(clusters)} 簇")
    return clusters, labels


# ==================== 主流程 ====================

def run(data_dir: str = DEFAULT_DATA_DIR, distance_threshold: float = DEFAULT_DISTANCE_THRESHOLD):

    # ---------- 加载文本 ----------
    common_texts: list = json.load(
        open(os.path.join(data_dir, COMMON_TEXT_FILE), encoding="utf-8")
    )
    specific_texts_map: dict = json.load(
        open(os.path.join(data_dir, SPECIFIC_TEXT_FILE), encoding="utf-8")
    )

    # ---------- 加载 embedding ----------
    print("加载 common embeddings ...")
    common_npz = np.load(os.path.join(data_dir, COMMON_EMB_FILE), allow_pickle=True)
    common_embs: np.ndarray = common_npz["embeddings"].astype(np.float32)   # (N, 1024)
    common_emb_texts: np.ndarray = common_npz["texts"]                      # (N,)

    print("加载 specific embeddings ...")
    specific_npz = np.load(os.path.join(data_dir, SPECIFIC_EMB_FILE), allow_pickle=True)
    specific_embs: np.ndarray = specific_npz["embeddings"].astype(np.float32)
    specific_emb_texts: np.ndarray = specific_npz["texts"]
    specific_emb_cats: np.ndarray = specific_npz["categories"]

    # 建立 text -> embedding 的快速索引（common）
    common_text2idx = {t: i for i, t in enumerate(common_emb_texts)}

    # ==================== common 聚类 ====================
    print("\n===== common_dimension 聚类 =====")
    ordered_embs = np.vstack([
        common_embs[common_text2idx[t]] for t in common_texts
    ])
    common_clusters, common_labels = group_to_clusters(
        common_texts, ordered_embs, distance_threshold, label="common"
    )

    # 保存完整簇信息
    common_out_path = os.path.join(data_dir, COMMON_OUTPUT)
    with open(common_out_path, "w", encoding="utf-8") as f:
        json.dump(common_clusters, f, ensure_ascii=False, indent=2)

    total_texts = sum(len(v) for v in common_clusters.values())
    print(f"  已保存: {common_out_path}  簇数={len(common_clusters)}  总条目={total_texts}")

    # 挑选每簇代表
    common_representatives = pick_representatives(
        common_clusters, common_labels, ordered_embs, common_texts
    )
    common_processed_path = os.path.join(data_dir, COMMON_PROCESSED_OUTPUT)
    with open(common_processed_path, "w", encoding="utf-8") as f:
        json.dump(common_representatives, f, ensure_ascii=False, indent=2)
    print(f"  已保存: {common_processed_path}  代表数={len(common_representatives)}")

    # ==================== specific 聚类 ====================
    print("\n===== specific_dimension 聚类（按类目） =====")
    specific_result = {}
    specific_processed = {}

    # 建立类目 -> (texts, embeddings) 映射
    cat_text2emb = {}
    for i, (t, cat) in enumerate(zip(specific_emb_texts, specific_emb_cats)):
        cat_text2emb.setdefault(cat, {"texts": [], "embs": []})
        cat_text2emb[cat]["texts"].append(t)
        cat_text2emb[cat]["embs"].append(specific_embs[i])

    for cate, items in specific_texts_map.items():
        if cate not in cat_text2emb:
            print(f"  [{cate}] 警告：embedding 中未找到该类目，跳过")
            continue

        emb_lookup = {t: e for t, e in zip(cat_text2emb[cate]["texts"],
                                             cat_text2emb[cate]["embs"])}
        valid_texts = [t for t in items if t in emb_lookup]
        if not valid_texts:
            continue
        ordered_cat_embs = np.vstack([emb_lookup[t] for t in valid_texts])

        clusters, labels = group_to_clusters(
            valid_texts, ordered_cat_embs, distance_threshold, label=cate
        )
        specific_result[cate] = clusters

        # 挑选每簇代表
        reps = pick_representatives(clusters, labels, ordered_cat_embs, valid_texts)
        specific_processed[cate] = reps

    # 保存完整簇信息
    specific_out_path = os.path.join(data_dir, SPECIFIC_OUTPUT)
    with open(specific_out_path, "w", encoding="utf-8") as f:
        json.dump(specific_result, f, ensure_ascii=False, indent=2)

    total_specific = sum(
        sum(len(v) for v in cat_clusters.values())
        for cat_clusters in specific_result.values()
    )
    print(f"\n  已保存: {specific_out_path}  类目数={len(specific_result)}  总条目={total_specific}")

    # 保存代表文本
    specific_processed_path = os.path.join(data_dir, SPECIFIC_PROCESSED_OUTPUT)
    with open(specific_processed_path, "w", encoding="utf-8") as f:
        json.dump(specific_processed, f, ensure_ascii=False, indent=2)

    total_reps = sum(len(v) for v in specific_processed.values())
    print(f"  已保存: {specific_processed_path}  类目数={len(specific_processed)}  代表总数={total_reps}")

    # ---------- 统计 ----------
    print("\n===== 聚类结果统计 =====")
    print(f"  common  : {len(common_clusters)} 簇 → {len(common_representatives)} 条代表")
    for cate, cat_clusters in specific_result.items():
        n_texts = sum(len(v) for v in cat_clusters.values())
        n_reps = len(specific_processed.get(cate, []))
        print(f"  specific/{cate}: {len(cat_clusters)} 簇，共 {n_texts} 条 → {n_reps} 条代表")


def main():
    parser = argparse.ArgumentParser(description="维度文本层次聚类工具（余弦距离阈值）")
    parser.add_argument(
        "--data_dir",
        type=str,
        default=DEFAULT_DATA_DIR,
        help="数据目录（同时读取文本 JSON 和 embedding npz，输出也写入此处）",
    )
    parser.add_argument(
        "--distance_threshold",
        type=float,
        default=DEFAULT_DISTANCE_THRESHOLD,
        help=(
            f"余弦距离阈值（默认 {DEFAULT_DISTANCE_THRESHOLD}）。"
            "距离 = 1 - 余弦相似度，0.15 代表只有相似度 > 85%% 的文本才会聚在一起"
        ),
    )
    args = parser.parse_args()
    run(data_dir=args.data_dir, distance_threshold=args.distance_threshold)


if __name__ == "__main__":
    main()
