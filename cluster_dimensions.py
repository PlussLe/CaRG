"""
cluster_dimensions.py
~~~~~~~~~~~~~~~~~~~~~
Perform hierarchical clustering on common_dimension_texts and
specific_dimension_texts, and pick the representative text closest
to the centroid from each cluster.

Rules:
  - No preset cluster count; cosine-distance threshold controls granularity.
  - distance_threshold=0.15 means only texts with cosine similarity > 0.85
    are grouped into the same cluster.
  - Uses AgglomerativeClustering(metric='cosine', linkage='average').
  - For each cluster, compute the centroid (L2-normalised mean of cluster
    vectors) and pick the text with the smallest cosine distance.

Output format (JSON):
  common_dimension_cluster.json / specific_dimension_cluster.json
      Full text list per cluster

  common_cluster_processed.json
      ["Representative text A", "Representative text B", ...]   # one per cluster

  specific_cluster_processed.json
      {
          "Food": ["Representative text A", "Representative text B", ...],
          "Hotel": [...],
          ...
      }

Usage:
  python cluster_dimensions.py
  python cluster_dimensions.py --distance_threshold 0.15 --data_dir /path/to/data
"""

import json
import os
import argparse

import numpy as np
from sklearn.cluster import AgglomerativeClustering

# ==================== Configuration ====================

DEFAULT_DATA_DIR = (
    ""
    "/rubric_generation/data"
)
# Cosine distance threshold: distance = 1 - cosine_similarity
# 0.15 → only texts with similarity > 85% are grouped into the same cluster
DEFAULT_DISTANCE_THRESHOLD = 0.15

COMMON_TEXT_FILE = "common_dimension_texts.json"
SPECIFIC_TEXT_FILE = "specific_dimension_texts.json"
COMMON_EMB_FILE = "common_dimension_embeddings.npz"
SPECIFIC_EMB_FILE = "specific_dimension_embeddings.npz"
COMMON_OUTPUT = "common_dimension_cluster.json"
SPECIFIC_OUTPUT = "specific_dimension_cluster.json"
COMMON_PROCESSED_OUTPUT = "common_cluster_processed.json"
SPECIFIC_PROCESSED_OUTPUT = "specific_cluster_processed.json"


# ==================== Core Clustering Functions ====================

def agglomerative_cluster(
    embeddings: np.ndarray,
    texts: list,
    distance_threshold: float,
) -> tuple[dict, np.ndarray]:
    """
    Group texts using hierarchical clustering (cosine distance + average linkage).
    distance_threshold: maximum cosine distance allowed within a cluster
                        (= 1 - cosine similarity).
    embeddings: (N, D) float32, L2-normalised.

    Returns:
        clusters: {cluster_id(str): [text list]}
        labels  : (N,) int, cluster index for each text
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

    # Sort by cluster index
    clusters = {str(i): clusters[str(i)] for i in range(n_clusters) if str(i) in clusters}
    return clusters, labels


def pick_representatives(
    clusters: dict,
    labels: np.ndarray,
    embeddings: np.ndarray,
    texts: list,
) -> list:
    """
    Compute the centroid for each cluster (L2-normalised mean), then pick
    the text with the smallest cosine distance to that centroid.

    Args:
        clusters   : {cluster_id(str): [text list]}
        labels     : (N,) cluster index per text (aligned with texts/embeddings rows)
        embeddings : (N, D) float32, L2-normalised
        texts      : text list aligned with embeddings rows

    Returns:
        representatives: representative text list sorted by cluster index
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

        # Retrieve all vectors in this cluster
        cluster_indices = [text2idx[t] for t in cluster_texts]
        cluster_embs = embeddings[cluster_indices]  # (k, D)

        # Centroid = mean then L2-normalise
        centroid = cluster_embs.mean(axis=0)
        norm = np.linalg.norm(centroid)
        if norm > 0:
            centroid = centroid / norm

        # Cosine similarity = dot product (vectors already normalised)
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
    Unified entry point: perform hierarchical clustering on any set of texts.
    The distance threshold controls granularity; no preset cluster count needed.

    Returns:
        clusters: {cluster_id(str): [text list]}
        labels  : (N,) cluster index array
    """
    n = len(texts)
    if n == 1:
        return {"0": texts}, np.array([0])
    print(f"  [{label}] {n} entries, running AgglomerativeClustering(distance_threshold={distance_threshold})...")
    clusters, labels = agglomerative_cluster(embeddings, texts, distance_threshold)
    print(f"  [{label}] → {len(clusters)} clusters")
    return clusters, labels


# ==================== Main Flow ====================

def run(data_dir: str = DEFAULT_DATA_DIR, distance_threshold: float = DEFAULT_DISTANCE_THRESHOLD):

    # ---------- Load texts ----------
    common_texts: list = json.load(
        open(os.path.join(data_dir, COMMON_TEXT_FILE), encoding="utf-8")
    )
    specific_texts_map: dict = json.load(
        open(os.path.join(data_dir, SPECIFIC_TEXT_FILE), encoding="utf-8")
    )

    # ---------- Load embeddings ----------
    print("Loading common embeddings ...")
    common_npz = np.load(os.path.join(data_dir, COMMON_EMB_FILE), allow_pickle=True)
    common_embs: np.ndarray = common_npz["embeddings"].astype(np.float32)   # (N, 1024)
    common_emb_texts: np.ndarray = common_npz["texts"]                      # (N,)

    print("Loading specific embeddings ...")
    specific_npz = np.load(os.path.join(data_dir, SPECIFIC_EMB_FILE), allow_pickle=True)
    specific_embs: np.ndarray = specific_npz["embeddings"].astype(np.float32)
    specific_emb_texts: np.ndarray = specific_npz["texts"]
    specific_emb_cats: np.ndarray = specific_npz["categories"]

    # Build text -> embedding fast index (common)
    common_text2idx = {t: i for i, t in enumerate(common_emb_texts)}

    # ==================== common clustering ====================
    print("\n===== common_dimension clustering =====")
    ordered_embs = np.vstack([
        common_embs[common_text2idx[t]] for t in common_texts
    ])
    common_clusters, common_labels = group_to_clusters(
        common_texts, ordered_embs, distance_threshold, label="common"
    )

    # Save full cluster info
    common_out_path = os.path.join(data_dir, COMMON_OUTPUT)
    with open(common_out_path, "w", encoding="utf-8") as f:
        json.dump(common_clusters, f, ensure_ascii=False, indent=2)

    total_texts = sum(len(v) for v in common_clusters.values())
    print(f"  Saved: {common_out_path}  clusters={len(common_clusters)}  total_entries={total_texts}")

    # Pick representatives per cluster
    common_representatives = pick_representatives(
        common_clusters, common_labels, ordered_embs, common_texts
    )
    common_processed_path = os.path.join(data_dir, COMMON_PROCESSED_OUTPUT)
    with open(common_processed_path, "w", encoding="utf-8") as f:
        json.dump(common_representatives, f, ensure_ascii=False, indent=2)
    print(f"  Saved: {common_processed_path}  representatives={len(common_representatives)}")

    # ==================== specific clustering ====================
    print("\n===== specific_dimension clustering (by category) =====")
    specific_result = {}
    specific_processed = {}

    # Build category -> (texts, embeddings) mapping
    cat_text2emb = {}
    for i, (t, cat) in enumerate(zip(specific_emb_texts, specific_emb_cats)):
        cat_text2emb.setdefault(cat, {"texts": [], "embs": []})
        cat_text2emb[cat]["texts"].append(t)
        cat_text2emb[cat]["embs"].append(specific_embs[i])

    for cate, items in specific_texts_map.items():
        if cate not in cat_text2emb:
            print(f"  [{cate}] Warning: category not found in embeddings, skipping")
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

        # Pick representatives per cluster
        reps = pick_representatives(clusters, labels, ordered_cat_embs, valid_texts)
        specific_processed[cate] = reps

    # Save full cluster info
    specific_out_path = os.path.join(data_dir, SPECIFIC_OUTPUT)
    with open(specific_out_path, "w", encoding="utf-8") as f:
        json.dump(specific_result, f, ensure_ascii=False, indent=2)

    total_specific = sum(
        sum(len(v) for v in cat_clusters.values())
        for cat_clusters in specific_result.values()
    )
    print(f"\n  Saved: {specific_out_path}  categories={len(specific_result)}  total_entries={total_specific}")

    # Save representative texts
    specific_processed_path = os.path.join(data_dir, SPECIFIC_PROCESSED_OUTPUT)
    with open(specific_processed_path, "w", encoding="utf-8") as f:
        json.dump(specific_processed, f, ensure_ascii=False, indent=2)

    total_reps = sum(len(v) for v in specific_processed.values())
    print(f"  Saved: {specific_processed_path}  categories={len(specific_processed)}  total_representatives={total_reps}")

    # ---------- Statistics ----------
    print("\n===== Clustering Result Statistics =====")
    print(f"  common  : {len(common_clusters)} clusters → {len(common_representatives)} representatives")
    for cate, cat_clusters in specific_result.items():
        n_texts = sum(len(v) for v in cat_clusters.values())
        n_reps = len(specific_processed.get(cate, []))
        print(f"  specific/{cate}: {len(cat_clusters)} clusters, {n_texts} entries → {n_reps} representatives")


def main():
    parser = argparse.ArgumentParser(description="Dimension text hierarchical clustering tool (cosine distance threshold)")
    parser.add_argument(
        "--data_dir",
        type=str,
        default=DEFAULT_DATA_DIR,
        help="Data directory (reads text JSON and embedding npz; outputs are also written here)",
    )
    parser.add_argument(
        "--distance_threshold",
        type=float,
        default=DEFAULT_DISTANCE_THRESHOLD,
        help=(
            f"Cosine distance threshold (default {DEFAULT_DISTANCE_THRESHOLD}). "
            "distance = 1 - cosine_similarity; 0.15 means only texts with similarity > 85%% are grouped together"
        ),
    )
    args = parser.parse_args()
    run(data_dir=args.data_dir, distance_threshold=args.distance_threshold)


if __name__ == "__main__":
    main()
