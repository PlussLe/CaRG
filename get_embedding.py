"""
get_embedding.py
~~~~~~~~~~~~~~~~
Read common_dimension_texts.json and specific_dimension_texts.json,
use the local BGE-M3 model to generate dense embeddings,
and save the results as .npz files.

Output files:
  data/common_dimension_embeddings.npz
      - embeddings: shape (N, 1024)  float32
      - texts: shape (N,)  str  (original text)

  data/specific_dimension_embeddings.npz
      - embeddings: shape (M, 1024)  float32
      - texts: shape (M,)  str
      - categories: shape (M,)  str  (first-level category)
"""

import json
import os
import argparse
from typing import List, Tuple

import numpy as np
import torch
from transformers import AutoTokenizer, AutoModel

# ==================== Configuration ====================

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


# ==================== Embedding Utility ====================

class BGEEmbedder:
    """
    Generate dense embeddings using the local BGE-M3 model (CLS pooling + L2 normalization).
    """

    def __init__(self, model_path: str, device: str = "auto", max_length: int = 512):
        print(f"[BGEEmbedder] Loading model: {model_path}")
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModel.from_pretrained(model_path, dtype=torch.float16)

        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.model.to(self.device)
        self.model.eval()
        self.max_length = max_length
        print(f"[BGEEmbedder] Using device: {self.device}")

    @torch.no_grad()
    def encode(self, texts: List[str], batch_size: int = 64) -> np.ndarray:
        """
        Encode a list of texts into a numpy float32 array, shape=(N, hidden_size).
        Uses CLS token representation + L2 normalization.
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
            # BGE-M3: take CLS token (last_hidden_state[:, 0, :])
            cls_emb = outputs.last_hidden_state[:, 0, :]  # (B, H)

            # L2 normalization
            cls_emb = torch.nn.functional.normalize(cls_emb, p=2, dim=-1)

            all_embeddings.append(cls_emb.cpu().float().numpy())

            done = end
            print(f"\r  Progress: {done}/{total} ({100*done/total:.1f}%)", end="", flush=True)

        print()  # newline
        return np.vstack(all_embeddings)  # (N, H)


# ==================== Data Loading ====================

def load_common(json_path: str) -> Tuple[List[str], None]:
    """Load common_dimension_texts.json, return (texts, None)."""
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    assert isinstance(data, list), "common_dimension_texts.json should be a list format"
    texts = [str(item).strip() for item in data if str(item).strip()]
    print(f"[common] Loaded {len(texts)} dimension texts")
    return texts


def load_specific(json_path: str) -> Tuple[List[str], List[str]]:
    """
    Load specific_dimension_texts.json, return (texts, categories).
    JSON structure: {category: [text, ...], ...}
    """
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    assert isinstance(data, dict), "specific_dimension_texts.json should be a dict format"

    texts, categories = [], []
    for cate, items in data.items():
        for item in items:
            t = str(item).strip()
            if t:
                texts.append(t)
                categories.append(cate)

    print(f"[specific] Loaded {len(texts)} dimension texts across {len(data)} categories")
    return texts, categories


# ==================== Main Pipeline ====================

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

    print(f"\n===== Processing common_dimension_texts =====")
    common_texts = load_common(common_json)
    print(f"  Starting encoding, batch_size={batch_size}...")
    common_embs = embedder.encode(common_texts, batch_size=batch_size)
    np.savez_compressed(
        common_out,
        embeddings=common_embs,
        texts=np.array(common_texts, dtype=object),
    )
    print(f"  Saved: {common_out}  shape={common_embs.shape}")

    # ---------- specific ----------
    specific_json = os.path.join(data_dir, SPECIFIC_INPUT)
    specific_out = os.path.join(data_dir, SPECIFIC_OUTPUT)

    print(f"\n===== Processing specific_dimension_texts =====")
    specific_texts, specific_cats = load_specific(specific_json)
    print(f"  Starting encoding, batch_size={batch_size}...")
    specific_embs = embedder.encode(specific_texts, batch_size=batch_size)
    np.savez_compressed(
        specific_out,
        embeddings=specific_embs,
        texts=np.array(specific_texts, dtype=object),
        categories=np.array(specific_cats, dtype=object),
    )
    print(f"  Saved: {specific_out}  shape={specific_embs.shape}")

    print("\n===== All done =====")
    print(f"  common  embeddings : {common_out}")
    print(f"  specific embeddings: {specific_out}")


def main():
    parser = argparse.ArgumentParser(description="BGE-M3 Dimension Text Embedding Generator")
    parser.add_argument(
        "--model_path",
        type=str,
        default=DEFAULT_MODEL_PATH,
        help="Local path to the BGE-M3 model",
    )
    parser.add_argument(
        "--data_dir",
        type=str,
        default=DEFAULT_DATA_DIR,
        help="Data directory containing input JSON files; output will also be written here",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=DEFAULT_BATCH_SIZE,
        help="Number of texts per encoding batch (default: 64)",
    )
    parser.add_argument(
        "--max_length",
        type=int,
        default=DEFAULT_MAX_LENGTH,
        help="Tokenizer maximum truncation length (default: 512)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Specify device, e.g. cuda / cpu / cuda:1; default: auto",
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
