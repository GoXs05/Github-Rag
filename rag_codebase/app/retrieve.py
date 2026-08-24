from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np

from app.embed import EmbedConfig, embed_with_openai, embed_with_sentence_transformers, read_jsonl
from app.index_faiss import load_faiss_index

from functools import lru_cache


Provider = Literal["st", "openai"]


@dataclass(frozen=True)
class RetrieveConfig:
    provider: Provider = "st"
    top_k: int = 5

    st_model_name: str = "sentence-transformers/all-MiniLM-L6-v2"
    openai_model: str = "text-embedding-3-small"

    normalize: bool = True


@lru_cache(maxsize=8)
def _cached_load_faiss_index(index_path_str: str):
    return load_faiss_index(Path(index_path_str))


@lru_cache(maxsize=8)
def _cached_read_jsonl(path_str: str) -> tuple[dict, ...]:
    # tuple keeps the cached value immutable
    rows = read_jsonl(Path(path_str))
    return tuple(rows)


@lru_cache(maxsize=8)
def _cached_chunk_text_map(chunks_path_str: str) -> dict[str, str]:
    chunks = read_jsonl(Path(chunks_path_str))
    return {c["chunk_id"]: c["text"] for c in chunks}


def retrieve_top_k(
    question: str,
    index_path: Path,
    embeddings_meta_path: Path,
    chunks_path: Path,
    cfg: RetrieveConfig,
) -> list[dict]:
    """Rank chunks by similarity to the question and return them with text and line ranges."""
    index = _cached_load_faiss_index(str(index_path.resolve()))

    meta = list(_cached_read_jsonl(str(embeddings_meta_path.resolve())))
    if not meta:
        raise ValueError(f"No metadata found in: {embeddings_meta_path}")

    chunk_text_map = _cached_chunk_text_map(str(chunks_path.resolve()))

    # query must use the same provider the index was built with
    e_cfg = EmbedConfig(
        provider=cfg.provider,
        st_model_name=cfg.st_model_name,
        openai_model=cfg.openai_model,
        batch_size=32,
        normalize=cfg.normalize,
    )

    if cfg.provider == "st":
        q_emb = embed_with_sentence_transformers([question], e_cfg)
    else:
        q_emb = embed_with_openai([question], e_cfg)

    q_emb = np.asarray(q_emb, dtype=np.float32)

    k = min(cfg.top_k, len(meta))
    scores, idxs = index.search(q_emb, k)
    scores = scores[0].tolist()
    idxs = idxs[0].tolist()

    results: list[dict] = []
    for rank, (score, idx) in enumerate(zip(scores, idxs), start=1):
        if idx < 0 or idx >= len(meta):
            continue
        m = meta[idx]
        cid = m["chunk_id"]
        results.append(
            {
                "rank": rank,
                "score": float(score),
                "chunk_id": cid,
                "rel_path": m["rel_path"],
                "start_line": int(m["start_line"]),
                "end_line": int(m["end_line"]),
                "text": chunk_text_map.get(cid, ""),
            }
        )

    return results
