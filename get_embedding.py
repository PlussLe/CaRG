"""
get_embedding.py
~~~~~~~~~~~~~~~~
读取 common_dimension_texts.json 和 specific_dimension_texts.json，
使用本地 BGE-M3 模型生成 dense embedding，并将结果保存为 .npz 文件。

输出文件:
  data/common_dimension_embeddings.npz
      - embeddings: shape (N, 1024)  float32
      - texts: shape (N,)  str  (原始文本)

  data/specific_dimension_embeddings.npz
      - embeddings: shape (M, 1024)  float32
      - texts: shape (M,)  str
      - categories: shape (M,)  str  (所属一级类目)
"""

import json
import os
import argparse
from typing import List, Tuple

import numpy as np
import torch
from transformers import AutoTokenizer, AutoModel

# ==================== 配置 ====================

DEFAULT_MODEL_PATH = (
    
)
DEFAULT_DATA_DIR = (
 
)

COMMON_INPUT = "common_dimension_texts.json"
SPECIFIC_INPUT = "specific_dimension_texts.json"
COMMON_OUTPUT = "common_dimension_embeddings.npz"
SPECIFIC_OUTPUT = "specific_dimension_embeddings.npz"

DEFAULT_BATCH_SIZE = 64
DEFAULT_MAX_LENGTH = 512


# ==================== Embedding 工具 ====================

class BGEEmbedder:
    """
    使用本地 BGE-M3 模型生成 dense embedding（CLS pooling + L2 归一化）。
    """

    def __init__(self, model_path: str, device: str = "auto", max_length: int = 512):
        print(f"[BGEEmbedder] 加载模型: {model_path}")
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModel.from_pretrained(model_path, dtype=torch.float16)

        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.model.to(self.device)
        self.model.eval()
        self.max_length = max_length
        print(f"[BGEEmbedder] 使用设备: {self.device}")

    @torch.no_grad()
    def encode(self, texts: List[str], batch_size: int = 64) -> np.ndarray:
        """
        将文本列表编码为 numpy float32 数组，shape=(N, hidden_size)。
        使用 CLS token 表示 + L2 归一化。
        """
        all_embeddings = []
        total = len(texts)

        for start in range(0, total, batch_size):
            end = min(start + batch_size, total)
            batch = texts[start:end]

            encoded = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            )
            encoded = {k: v.to(self.device) for k, v in encoded.items()}

            outputs = self.model(**encoded)
            # BGE-M3: 取 CLS token (last_hidden_state[:, 0, :])
            cls_emb = outputs.last_hidden_state[:, 0, :]  # (B, H)

            # L2 归一化
            cls_emb = torch.nn.functional.normalize(cls_emb, p=2, dim=-1)

            all_embeddings.append(cls_emb.cpu().float().numpy())

            done = end
            print(f"\r  进度: {done}/{total} ({100*done/total:.1f}%)", end="", flush=True)

        print()  # 换行
        return np.vstack(all_embeddings)  # (N, H)


# ==================== 数据加载 ====================

def load_common(json_path: str) -> Tuple[List[str], None]:
    """加载 common_dimension_texts.json，返回 (texts, None)。"""
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    assert isinstance(data, list), "common_dimension_texts.json 应为 list 格式"
    texts = [str(item).strip() for item in data if str(item).strip()]
    print(f"[common] 共加载 {len(texts)} 条维度文本")
    return texts


def load_specific(json_path: str) -> Tuple[List[str], List[str]]:
    """
    加载 specific_dimension_texts.json，返回 (texts, categories)。
    json 结构: {类目: [text, ...], ...}
    """
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    assert isinstance(data, dict), "specific_dimension_texts.json 应为 dict 格式"

    texts, categories = [], []
    for cate, items in data.items():
        for item in items:
            t = str(item).strip()
            if t:
                texts.append(t)
                categories.append(cate)

    print(f"[specific] 共加载 {len(texts)} 条维度文本，涵盖 {len(data)} 个类目")
    return texts, categories


# ==================== 主流程 ====================

def run(
    model_path: str = DEFAULT_MODEL_PATH,
    data_dir: str = DEFAULT_DATA_DIR,
    batch_size: int = DEFAULT_BATCH_SIZE,
    max_length: int = DEFAULT_MAX_LENGTH,
    device: str = "auto",
):
    os.makedirs(data_dir, exist_ok=True)

    embedder = BGEEmbedder(model_path=model_path, device=device, max_length=max_length)

    # ---------- common ----------
    common_json = os.path.join(data_dir, COMMON_INPUT)
    common_out = os.path.join(data_dir, COMMON_OUTPUT)

    print(f"\n===== 处理 common_dimension_texts =====")
    common_texts = load_common(common_json)
    print(f"  开始编码，batch_size={batch_size}...")
    common_embs = embedder.encode(common_texts, batch_size=batch_size)
    np.savez_compressed(
        common_out,
        embeddings=common_embs,
        texts=np.array(common_texts, dtype=object),
    )
    print(f"  已保存: {common_out}  shape={common_embs.shape}")

    # ---------- specific ----------
    specific_json = os.path.join(data_dir, SPECIFIC_INPUT)
    specific_out = os.path.join(data_dir, SPECIFIC_OUTPUT)

    print(f"\n===== 处理 specific_dimension_texts =====")
    specific_texts, specific_cats = load_specific(specific_json)
    print(f"  开始编码，batch_size={batch_size}...")
    specific_embs = embedder.encode(specific_texts, batch_size=batch_size)
    np.savez_compressed(
        specific_out,
        embeddings=specific_embs,
        texts=np.array(specific_texts, dtype=object),
        categories=np.array(specific_cats, dtype=object),
    )
    print(f"  已保存: {specific_out}  shape={specific_embs.shape}")

    print("\n===== 全部完成 =====")
    print(f"  common  embeddings : {common_out}")
    print(f"  specific embeddings: {specific_out}")


def main():
    parser = argparse.ArgumentParser(description="BGE-M3 维度文本 Embedding 生成工具")
    parser.add_argument(
        "--model_path",
        type=str,
        default=DEFAULT_MODEL_PATH,
        help="BGE-M3 模型本地路径",
    )
    parser.add_argument(
        "--data_dir",
        type=str,
        default=DEFAULT_DATA_DIR,
        help="数据目录，需包含输入 JSON 文件，输出也写入该目录",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help="每批编码的文本数量（默认 64）",
    )
    parser.add_argument(
        "--max_length",
        type=int,
        default=DEFAULT_MAX_LENGTH,
        help="tokenizer 最大截断长度（默认 512）",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="指定设备，如 cuda / cpu / cuda:1，默认 auto",
    )
    args = parser.parse_args()

    run(
        model_path=args.model_path,
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        max_length=args.max_length,
        device=args.device,
    )


if __name__ == "__main__":
    main()
