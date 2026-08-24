from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True)
class RetrievalMetrics:
    recall_at_k: float
    mrr: float


def recall_at_k(retrieved_ids: list[str], relevant_ids: set[str], k: int) -> float:
    if not relevant_ids:
        return 0.0
    topk = retrieved_ids[:k]
    return 1.0 if any(rid in relevant_ids for rid in topk) else 0.0


def reciprocal_rank(retrieved_ids: list[str], relevant_ids: set[str]) -> float:
    for i, rid in enumerate(retrieved_ids, start=1):
        if rid in relevant_ids:
            return 1.0 / i
    return 0.0


def aggregate_metrics(rows: Iterable[tuple[list[str], set[str], int]]) -> RetrievalMetrics:
    recalls = []
    rrs = []
    n = 0
    for retrieved_ids, relevant_ids, k in rows:
        n += 1
        recalls.append(recall_at_k(retrieved_ids, relevant_ids, k))
        rrs.append(reciprocal_rank(retrieved_ids, relevant_ids))

    if n == 0:
        return RetrievalMetrics(recall_at_k=0.0, mrr=0.0)

    return RetrievalMetrics(
        recall_at_k=sum(recalls) / n,
        mrr=sum(rrs) / n,
    )
