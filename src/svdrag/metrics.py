"""Retrieval quality, storage footprint, and query latency metrics."""

from __future__ import annotations

import time
from typing import Mapping, Sequence

import numpy as np

from svdrag.retrieve import topk


def recall_at_k(
    idx: np.ndarray,
    doc_ids: Sequence[str],
    query_ids: Sequence[str],
    qrels: Mapping[str, Mapping[str, int]],
    k: int,
) -> float:
    """Compute mean Recall@k across all queries with at least one relevant document."""
    if k <= 0:
        raise ValueError(f"k must be positive, got {k}.")
    idx_arr = np.asarray(idx)
    if idx_arr.ndim != 2:
        raise ValueError(f"Expected 2D idx array, got shape {idx_arr.shape}.")
    if idx_arr.shape[0] != len(query_ids):
        raise ValueError(
            f"Row count of idx ({idx_arr.shape[0]}) does not match len(query_ids) ({len(query_ids)})."
        )

    recalls: list[float] = []
    for qi, qid in enumerate(query_ids):
        rel_map = qrels.get(qid, {})
        rel_docs = {did for did, score in rel_map.items() if score > 0}
        if not rel_docs:
            continue
        retrieved = [doc_ids[int(doc_i)] for doc_i in idx_arr[qi, :k]]
        hits = sum(1 for did in retrieved if did in rel_docs)
        recalls.append(hits / len(rel_docs))

    return float(np.mean(recalls)) if recalls else 0.0


def ndcg_at_k(
    idx: np.ndarray,
    doc_ids: Sequence[str],
    query_ids: Sequence[str],
    qrels: Mapping[str, Mapping[str, int]],
    k: int,
) -> float:
    """Compute mean nDCG@k using qrels relevance scores (BEIR / TREC linear gain).

    Uses ``DCG@k = sum_{r=1..k} rel_r / log2(r + 1)`` divided by ``IDCG@k``.
    For binary relevance (``rel in {0, 1}``, as in FiQA-2018), linear and
    exponential gains are identical.
    """
    if k <= 0:
        raise ValueError(f"k must be positive, got {k}.")
    idx_arr = np.asarray(idx)
    if idx_arr.ndim != 2:
        raise ValueError(f"Expected 2D idx array, got shape {idx_arr.shape}.")
    if idx_arr.shape[0] != len(query_ids):
        raise ValueError(
            f"Row count of idx ({idx_arr.shape[0]}) does not match len(query_ids) ({len(query_ids)})."
        )

    discounts = 1.0 / np.log2(np.arange(2, k + 2, dtype=np.float64))
    ndcgs: list[float] = []

    for qi, qid in enumerate(query_ids):
        rel_map = qrels.get(qid, {})
        pos_rels = sorted(
            (float(score) for score in rel_map.values() if score > 0),
            reverse=True,
        )
        if not pos_rels:
            continue

        ideal = np.asarray(pos_rels[:k], dtype=np.float64)
        idcg = float(np.sum(ideal * discounts[: ideal.size]))
        if idcg <= 0.0:
            continue

        row = idx_arr[qi, :k]
        gains = np.fromiter(
            (max(0.0, float(rel_map.get(doc_ids[int(doc_i)], 0))) for doc_i in row),
            dtype=np.float64,
            count=len(row),
        )
        dcg = float(np.sum(gains * discounts[: gains.size]))
        ndcgs.append(dcg / idcg)

    return float(np.mean(ndcgs)) if ndcgs else 0.0


def storage_mb(n: int, d: int, k: int, method: str) -> float:
    """Compute float32 embedding storage footprint in megabytes (base-10, / 1e6).

    Full baseline uses ``n * d * 4 / 1e6``; reduced methods store the compressed
    corpus plus projection matrix ``(n * k + d * k) * 4 / 1e6``.
    """
    if n < 0 or d < 0 or k < 0:
        raise ValueError(f"n, d, k must be non-negative, got ({n}, {d}, {k}).")
    if method == "full":
        return float(n * d * 4 / 1e6)
    return float((n * k + d * k) * 4 / 1e6)


def time_search(
    Z_docs: np.ndarray,
    Z_queries: np.ndarray,
    k: int,
    repeats: int = 3,
) -> float:
    """Measure median brute-force search latency in milliseconds per query.

    Runs 1 unmeasured warm-up call followed by ``repeats`` batched ``topk`` calls
    divided by ``n_queries``, returning the median latency in ms/query.
    """
    if repeats <= 0:
        raise ValueError(f"repeats must be positive, got {repeats}.")
    if k <= 0:
        raise ValueError(f"k must be positive, got {k}.")

    docs = np.asarray(Z_docs)
    queries = np.asarray(Z_queries)
    if queries.ndim == 1:
        queries = queries[np.newaxis, :]
    n_queries = queries.shape[0]
    if n_queries == 0:
        return 0.0

    # Warm-up pass (not timed).
    topk(docs, queries, k)

    timings_ms: list[float] = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        topk(docs, queries, k)
        t1 = time.perf_counter()
        timings_ms.append((t1 - t0) * 1000.0 / n_queries)

    return float(np.median(timings_ms))
