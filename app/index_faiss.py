from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import faiss
import numpy as np


IndexType = Literal["ip", "l2"]


@dataclass(frozen=True)
class FaissIndexConfig:
    index_type: IndexType = "ip"
    use_gpu: bool = False


def build_faiss_index(embeddings: np.ndarray, cfg: FaissIndexConfig) -> faiss.Index:
    if embeddings.dtype != np.float32:
        embeddings = embeddings.astype(np.float32)

    if embeddings.ndim != 2:
        raise ValueError(f"embeddings must be 2D [N, D], got {embeddings.shape}")

    n, d = embeddings.shape

    if cfg.index_type == "ip":
        index = faiss.IndexFlatIP(d)
    elif cfg.index_type == "l2":
        index = faiss.IndexFlatL2(d)
    else:
        raise ValueError(f"Unknown index_type: {cfg.index_type}")

    index.add(embeddings)
    if index.ntotal != n:
        raise RuntimeError(f"Faiss index size mismatch: expected {n}, got {index.ntotal}")

    return index


def save_faiss_index(index: faiss.Index, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(out_path))


def load_faiss_index(path: Path) -> faiss.Index:
    if not path.exists():
        raise FileNotFoundError(f"Faiss index not found: {path}")
    return faiss.read_index(str(path))
