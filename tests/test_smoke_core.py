"""Offline end-to-end smoke test on synthetic 2000x64 data via core modules."""

from __future__ import annotations

import numpy as np
import pytest

from svdrag.data import make_synthetic
from svdrag.metrics import ndcg_at_k, recall_at_k, storage_mb, time_search
from svdrag.reduce import (
    REDUCTION_METHODS,
    energy_ratio,
    make_reducer,
    recon_rel_err,
    svd_spectrum,
)
from svdrag.retrieve import topk


def test_smoke_synthetic_2000x64_pipeline() -> None:
    n_docs, d, n_queries = 2000, 64, 50
    doc_ids, doc_texts, query_ids, query_texts, qrels, E, Q = make_synthetic(
        n_docs=n_docs, d=d, n_queries=n_queries, seed=42
    )
    assert len(doc_texts) == n_docs
    assert len(query_texts) == n_queries

    sigma = svd_spectrum(E)
    assert sigma.shape == (d,)
    assert np.all(np.diff(sigma) <= 1e-6)

    # Full baseline
    full_red = make_reducer("full").fit(E)
    Z_docs_full = full_red.transform_docs(E, k=d)
    Z_q_full = full_red.transform_queries(Q, k=d)
    idx_full = topk(Z_docs_full, Z_q_full, k=100)
    r10_full = recall_at_k(idx_full, doc_ids, query_ids, qrels, k=10)
    n10_full = ndcg_at_k(idx_full, doc_ids, query_ids, qrels, k=10)
    r100_full = recall_at_k(idx_full, doc_ids, query_ids, qrels, k=100)

    assert r10_full > 0.8
    assert n10_full > 0.8
    assert r100_full >= r10_full

    # SVD k=d reproduces full ranking identically
    svd_red = make_reducer("svd").fit(E)
    idx_svd_d = topk(svd_red.transform_docs(E, d), svd_red.transform_queries(Q, d), k=100)
    np.testing.assert_array_equal(idx_svd_d[:, :10], idx_full[:, :10])

    # SVD at k=16 captures latent signal far better than naive truncation & random projection
    k_comp = 16
    r10_svd_16 = recall_at_k(
        topk(svd_red.transform_docs(E, k_comp), svd_red.transform_queries(Q, k_comp), k=10),
        doc_ids,
        query_ids,
        qrels,
        k=10,
    )
    naive_red = make_reducer("naive").fit(E)
    r10_naive_16 = recall_at_k(
        topk(naive_red.transform_docs(E, k_comp), naive_red.transform_queries(Q, k_comp), k=10),
        doc_ids,
        query_ids,
        qrels,
        k=10,
    )
    rand_red = make_reducer("random", seed=42).fit(E)
    r10_rand_16 = recall_at_k(
        topk(rand_red.transform_docs(E, k_comp), rand_red.transform_queries(Q, k_comp), k=10),
        doc_ids,
        query_ids,
        qrels,
        k=10,
    )
    assert r10_svd_16 > r10_naive_16
    assert r10_svd_16 > r10_rand_16

    # Monotonic energy ratio & reconstruction error across k grid
    ks = [8, 16, 32, 64]
    energies = [energy_ratio(sigma, k) for k in ks]
    errors = [recon_rel_err(sigma, k) for k in ks]
    assert energies == sorted(energies)
    assert errors == sorted(errors, reverse=True)
    assert energies[-1] == pytest.approx(1.0)
    assert errors[-1] == pytest.approx(0.0, abs=1e-6)

    # All 7 methods run end-to-end with valid metrics & timing
    for method in REDUCTION_METHODS:
        red = make_reducer(method, seed=42).fit(E)
        k_eval = d if method == "full" else 16
        Zd = red.transform_docs(E, k=k_eval)
        Zq = red.transform_queries(Q, k=k_eval)
        idx = topk(Zd, Zq, k=100)

        r10 = recall_at_k(idx, doc_ids, query_ids, qrels, k=10)
        n10 = ndcg_at_k(idx, doc_ids, query_ids, qrels, k=10)
        r100 = recall_at_k(idx, doc_ids, query_ids, qrels, k=100)
        mb = storage_mb(n_docs, d, k_eval, method)
        lat = time_search(Zd, Zq, k=10, repeats=3)

        assert 0.0 <= r10 <= 1.0
        assert 0.0 <= n10 <= 1.0
        assert r10 <= r100 <= 1.0
        assert mb > 0.0
        assert lat > 0.0
