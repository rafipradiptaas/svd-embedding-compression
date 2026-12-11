"""Unit tests for svdrag.retrieve and svdrag.metrics."""

from __future__ import annotations

import math

import numpy as np
import pytest

from svdrag.metrics import ndcg_at_k, recall_at_k, storage_mb, time_search
from svdrag.retrieve import topk


def test_topk_ordering_and_edge_cases() -> None:
    # 5 docs in 2D, 2 queries
    Z_docs = np.array(
        [
            [1.0, 0.0],   # doc 0
            [0.8, 0.6],   # doc 1
            [0.6, 0.8],   # doc 2
            [0.0, 1.0],   # doc 3
            [-1.0, 0.0],  # doc 4
        ],
        dtype=np.float32,
    )
    Z_queries = np.array(
        [
            [1.0, 0.0],  # closest: 0 (1.0), 1 (0.8), 2 (0.6), 3 (0.0), 4 (-1.0)
            [0.0, 1.0],  # closest: 3 (1.0), 2 (0.8), 1 (0.6), 0 (0.0), 4 (0.0)
        ],
        dtype=np.float32,
    )

    idx_3 = topk(Z_docs, Z_queries, k=3)
    np.testing.assert_array_equal(idx_3, [[0, 1, 2], [3, 2, 1]])

    # k == n_docs and k > n_docs clamp gracefully
    idx_5 = topk(Z_docs, Z_queries, k=5)
    assert idx_5.shape == (2, 5)
    np.testing.assert_array_equal(idx_5[0], [0, 1, 2, 3, 4])

    idx_10 = topk(Z_docs, Z_queries, k=10)
    assert idx_10.shape == (2, 5)


def test_recall_and_ndcg_handcrafted_binary() -> None:
    doc_ids = ["d0", "d1", "d2", "d3", "d4"]
    query_ids = ["q1", "q2"]
    qrels = {
        "q1": {"d0": 1, "d2": 1},  # 2 relevant docs
        "q2": {"d3": 1},           # 1 relevant doc
    }
    # q1 retrieves [d0, d1, d2, d3] -> at k=2: 1/2 hit (d0 at rank 1); at k=3: 2/2 hits (d0@1, d2@3)
    # q2 retrieves [d1, d3, d0, d2] -> at k=2: 1/1 hit (d3 at rank 2); at k=3: 1/1 hit (d3@2)
    idx = np.array(
        [
            [0, 1, 2, 3],
            [1, 3, 0, 2],
        ],
        dtype=np.int64,
    )

    # Recall@2: q1=0.5, q2=1.0 -> mean 0.75
    assert recall_at_k(idx, doc_ids, query_ids, qrels, k=2) == pytest.approx(0.75)
    # Recall@3: q1=1.0, q2=1.0 -> mean 1.0
    assert recall_at_k(idx, doc_ids, query_ids, qrels, k=3) == pytest.approx(1.0)
    # Recall@1: q1=0.5, q2=0.0 -> mean 0.25
    assert recall_at_k(idx, doc_ids, query_ids, qrels, k=1) == pytest.approx(0.25)

    # nDCG@3:
    # q1: DCG = 1/log2(2) + 0 + 1/log2(4) = 1.0 + 0.5 = 1.5
    #     IDCG = 1/log2(2) + 1/log2(3) = 1.0 + 1/log2(3)
    # q2: DCG = 0 + 1/log2(3) = 1/log2(3); IDCG = 1/log2(2) = 1.0
    ndcg_q1 = (1.0 + 1.0 / math.log2(4)) / (1.0 + 1.0 / math.log2(3))
    ndcg_q2 = (1.0 / math.log2(3)) / 1.0
    expected_ndcg3 = (ndcg_q1 + ndcg_q2) / 2.0
    assert ndcg_at_k(idx, doc_ids, query_ids, qrels, k=3) == pytest.approx(
        expected_ndcg3, abs=1e-12
    )


def test_ndcg_graded_relevance() -> None:
    doc_ids = ["d0", "d1", "d2"]
    query_ids = ["q1"]
    qrels = {"q1": {"d0": 1, "d1": 3}}
    # Retrieved order: [d0 (rel=1), d1 (rel=3), d2 (rel=0)]
    idx = np.array([[0, 1, 2]], dtype=np.int64)

    dcg = 1.0 / math.log2(2) + 3.0 / math.log2(3)
    idcg = 3.0 / math.log2(2) + 1.0 / math.log2(3)
    assert ndcg_at_k(idx, doc_ids, query_ids, qrels, k=2) == pytest.approx(
        dcg / idcg, abs=1e-12
    )

    # Perfect ranking gives 1.0
    idx_perfect = np.array([[1, 0, 2]], dtype=np.int64)
    assert ndcg_at_k(idx_perfect, doc_ids, query_ids, qrels, k=2) == pytest.approx(1.0)


def test_storage_mb_formula() -> None:
    # Full: n * d * 4 / 1e6
    assert storage_mb(50_000, 768, 768, "full") == pytest.approx(
        50_000 * 768 * 4 / 1e6
    )
    # Reduced: (n * k + d * k) * 4 / 1e6
    for method in ("svd", "naive", "random", "svd_centered", "svd_sample10", "svd_droptop"):
        assert storage_mb(50_000, 768, 128, method) == pytest.approx(
            (50_000 * 128 + 768 * 128) * 4 / 1e6
        )


def test_time_search_returns_positive_ms() -> None:
    rng = np.random.default_rng(42)
    Z_docs = rng.standard_normal((500, 32)).astype(np.float32)
    Z_queries = rng.standard_normal((20, 32)).astype(np.float32)
    ms = time_search(Z_docs, Z_queries, k=10, repeats=3)
    assert isinstance(ms, float)
    assert ms > 0.0
