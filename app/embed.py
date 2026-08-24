from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Literal, Optional

import numpy as np
from dotenv import load_dotenv
from tqdm import tqdm

from functools import lru_cache

Provider = Literal["st", "openai"]


@dataclass(frozen=True)
class EmbedConfig:
    provider: Provider = "st"

    # sentence-transformers
    st_model_name: str = "sentence-transformers/all-MiniLM-L6-v2"

    # OpenAI embeddings
    openai_model: str = "text-embedding-3-small"

    batch_size: int = 64
    normalize: bool = True  # unit vectors make inner product a cosine score


@lru_cache(maxsize=4)
def _get_st_model(model_name: str):
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(model_name)


@lru_cache(maxsize=2)
def _get_openai_client(api_key: str):
    from openai import OpenAI
    return OpenAI(api_key=api_key)


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    out: list[dict] = []
    with path.open("r", encoding="utf-8") as f:
        for i, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise ValueError(f"Bad JSON on line {i} of {path}: {e}") from e
    return out


def write_jsonl(records: Iterable[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _l2_normalize(mat: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    return mat / np.maximum(norms, eps)


def embed_with_sentence_transformers(texts: list[str], cfg: EmbedConfig) -> np.ndarray:
    model = _get_st_model(cfg.st_model_name)

    # FAISS needs float32, so cast after encoding
    emb = model.encode(
        texts,
        batch_size=cfg.batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=cfg.normalize,
    )
    emb = np.asarray(emb, dtype=np.float32)
    return emb


def embed_with_openai(texts: list[str], cfg: EmbedConfig) -> np.ndarray:
    load_dotenv()
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("OPENAI_API_KEY not set. Put it in .env")

    client = _get_openai_client(api_key)

    all_vecs: list[list[float]] = []
    bs = max(1, cfg.batch_size)

    for i in tqdm(range(0, len(texts), bs), desc="OpenAI embeddings"):
        batch = texts[i : i + bs]
        resp = client.embeddings.create(model=cfg.openai_model, input=batch)
        batch_vecs = [d.embedding for d in resp.data]
        all_vecs.extend(batch_vecs)

    emb = np.asarray(all_vecs, dtype=np.float32)
    if cfg.normalize:
        emb = _l2_normalize(emb)
    return emb


def embed_chunks_file(
    chunks_path: Path,
    out_embeddings_npy: Path,
    out_meta_jsonl: Path,
    cfg: EmbedConfig,
) -> tuple[int, int]:
    """Embed every chunk, then write the matrix and its row-aligned metadata. Returns (num_chunks, dim)."""
    chunks = read_jsonl(chunks_path)
    if not chunks:
        raise ValueError(f"No chunks found in: {chunks_path}")

    texts = [c["text"] for c in chunks]

    if cfg.provider == "st":
        emb = embed_with_sentence_transformers(texts, cfg)
    elif cfg.provider == "openai":
        emb = embed_with_openai(texts, cfg)
    else:
        raise ValueError(f"Unknown provider: {cfg.provider}")

    if emb.shape[0] != len(chunks):
        raise RuntimeError("Embedding count mismatch with chunk count")

    out_embeddings_npy.parent.mkdir(parents=True, exist_ok=True)
    np.save(out_embeddings_npy, emb)

    # row order here must match the embedding matrix
    meta = []
    for c in chunks:
        meta.append(
            {
                "chunk_id": c["chunk_id"],
                "rel_path": c["rel_path"],
                "start_line": c["start_line"],
                "end_line": c["end_line"],
            }
        )
    write_jsonl(meta, out_meta_jsonl)

    return int(emb.shape[0]), int(emb.shape[1])
