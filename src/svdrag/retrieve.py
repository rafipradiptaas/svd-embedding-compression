"""Brute-force exact inner-product / cosine top-k retrieval."""

from __future__ import annotations

import numpy as np


def cosine_similarity(Z_docs: np.ndarray, Z_queries: np.ndarray) -> np.ndarray:
    """Compute exact cosine similarity matrix of shape ``(n_queries, n_docs)``.

    Works on both L2-normalized and unnormalized embeddings.
    """
    docs = np.asarray(Z_docs)
    queries = np.asarray(Z_queries)
    if docs.ndim != 2:
        raise ValueError(f"Expected 2D Z_docs, got shape {docs.shape}.")
    if queries.ndim == 1:
        queries = queries[np.newaxis, :]
    elif queries.ndim != 2:
        raise ValueError(f"Expected 1D or 2D Z_queries, got shape {queries.shape}.")
    if docs.shape[1] != queries.shape[1]:
        raise ValueError(
            f"Dimension mismatch: Z_docs has {docs.shape[1]}, Z_queries has {queries.shape[1]}."
        )

    doc_norms = np.linalg.norm(docs, axis=1, keepdims=True)
    query_norms = np.linalg.norm(queries, axis=1, keepdims=True)
    denom = query_norms @ doc_norms.T
    denom = np.where(denom == 0.0, 1.0, denom)
    return (queries @ docs.T) / denom


def topk(Z_docs: np.ndarray, Z_queries: np.ndarray, k: int) -> np.ndarray:
    """Return top-k document indices per query sorted by descending dot-product score.

    Assumes ``Z_docs`` and ``Z_queries`` are L2-normalized so dot product equals
    cosine similarity. Uses batched matrix multiplication plus ``np.argpartition``.

    Args:
        Z_docs: Corpus embeddings of shape ``(n_docs, d)``.
        Z_queries: Query embeddings of shape ``(n_queries, d)`` (or ``(d,)``).
        k: Number of top documents to retrieve per query.

    Returns:
        Integer array of shape ``(n_queries, min(k, n_docs))`` with document
        indices ordered from highest to lowest similarity score.
    """
    if k <= 0:
        raise ValueError(f"k must be positive, got {k}.")

    docs = np.asarray(Z_docs)
    queries = np.asarray(Z_queries)
    if docs.ndim != 2:
        raise ValueError(f"Expected 2D Z_docs, got shape {docs.shape}.")
    if queries.ndim == 1:
        queries = queries[np.newaxis, :]
    elif queries.ndim != 2:
        raise ValueError(f"Expected 1D or 2D Z_queries, got shape {queries.shape}.")
    if docs.shape[1] != queries.shape[1]:
        raise ValueError(
            f"Dimension mismatch: Z_docs has {docs.shape[1]}, Z_queries has {queries.shape[1]}."
        )

    n_docs = docs.shape[0]
    n_queries = queries.shape[0]
    k_eff = min(k, n_docs)
    if n_queries == 0 or n_docs == 0:
        return np.empty((n_queries, k_eff), dtype=np.int64)

    scores = queries @ docs.T

    if k_eff < n_docs:
        part_idx = np.argpartition(-scores, kth=k_eff - 1, axis=1)[:, :k_eff]
        part_scores = np.take_along_axis(scores, part_idx, axis=1)
        order = np.argsort(-part_scores, axis=1, kind="stable")
        idx = np.take_along_axis(part_idx, order, axis=1)
    else:
        idx = np.argsort(-scores, axis=1, kind="stable")

    return idx.astype(np.int64, copy=False)
