"""Unit tests for dimensionality reduction methods in svdrag.reduce."""

from __future__ import annotations

import numpy as np
import pytest

from svdrag.reduce import (
    REDUCTION_METHODS,
    energy_ratio,
    l2_normalize,
    make_reducer,
    recon_rel_err,
    svd_spectrum,
)
from svdrag.retrieve import topk


def _random_unit_embeddings(
    n: int, d: int, seed: int = 0
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return l2_normalize(rng.standard_normal((n, d)).astype(np.float32))


def test_svd_k_equals_d_matches_full_ranking() -> None:
    E = _random_unit_embeddings(200, 32, seed=10)
    Q = _random_unit_embeddings(25, 32, seed=11)

    full_red = make_reducer("full").fit(E)
    svd_red = make_reducer("svd").fit(E)

    Z_docs_full = full_red.transform_docs(E, k=32)
    Z_q_full = full_red.transform_queries(Q, k=32)

    Z_docs_svd = svd_red.transform_docs(E, k=32)
    Z_q_svd = svd_red.transform_queries(Q, k=32)

    # Orthogonal transform V preserves inner products and L2 norms.
    scores_full = Z_q_full @ Z_docs_full.T
    scores_svd = Z_q_svd @ Z_docs_svd.T
    np.testing.assert_allclose(scores_svd, scores_full, atol=1e-5)

    idx_full = topk(Z_docs_full, Z_q_full, k=10)
    idx_svd = topk(Z_docs_svd, Z_q_svd, k=10)
    np.testing.assert_array_equal(idx_svd, idx_full)


@pytest.mark.parametrize("method", REDUCTION_METHODS)
def test_all_reducers_shapes_and_normalization(method: str) -> None:
    E = _random_unit_embeddings(120, 16, seed=7)
    Q = _random_unit_embeddings(10, 16, seed=8)
    red = make_reducer(method, seed=42).fit(E)

    k = 16 if method == "full" else 8
    Zd = red.transform_docs(E, k=k)
    Zq = red.transform_queries(Q, k=k)

    assert Zd.shape == (120, k)
    assert Zq.shape == (10, k)
    assert Zd.dtype == np.float32
    assert Zq.dtype == np.float32
    np.testing.assert_allclose(np.linalg.norm(Zd, axis=1), 1.0, atol=1e-5)
    np.testing.assert_allclose(np.linalg.norm(Zq, axis=1), 1.0, atol=1e-5)


def test_random_reducer_reproducibility_and_seed_variation() -> None:
    E = _random_unit_embeddings(50, 16, seed=1)
    Q = _random_unit_embeddings(5, 16, seed=2)

    r1 = make_reducer("random", seed=42).fit(E)
    r2 = make_reducer("random", seed=42).fit(E)
    r3 = make_reducer("random", seed=43).fit(E)

    # Same seed gives identical outputs regardless of call order.
    np.testing.assert_array_equal(r1.transform_docs(E, 8), r2.transform_docs(E, 8))
    np.testing.assert_array_equal(r1.transform_queries(Q, 8), r2.transform_queries(Q, 8))
    assert not np.allclose(r1.transform_docs(E, 8), r3.transform_docs(E, 8))

    # Docs and queries share the exact same projection matrix (identical vector -> identical projection).
    q_dup = E[:3].copy()
    np.testing.assert_allclose(
        r1.transform_docs(E[:3], 8), r1.transform_queries(q_dup, 8), atol=1e-6
    )


def test_svd_centered_subtracts_corpus_mean() -> None:
    rng = np.random.default_rng(123)
    mean_shift = np.linspace(1.0, 5.0, 8)
    E = rng.standard_normal((40, 8)) + mean_shift
    Q = rng.standard_normal((5, 8)) + mean_shift

    red = make_reducer("svd_centered", normalize=False).fit(E)
    mu = E.mean(axis=0)
    _, _, Vt = np.linalg.svd(E - mu, full_matrices=False)
    expected_docs = (E - mu) @ Vt[:4].T
    expected_q = (Q - mu) @ Vt[:4].T

    np.testing.assert_allclose(red.transform_docs(E, 4), expected_docs, atol=1e-12)
    np.testing.assert_allclose(red.transform_queries(Q, 4), expected_q, atol=1e-12)


def test_svd_droptop_uses_components_2_to_k_plus_1() -> None:
    E = _random_unit_embeddings(60, 12, seed=21).astype(np.float64)
    Q = _random_unit_embeddings(4, 12, seed=22).astype(np.float64)

    _, _, Vt = np.linalg.svd(E, full_matrices=False)
    red = make_reducer("svd_droptop", normalize=False).fit(E)

    Zd_4 = red.transform_docs(E, 4)
    Zq_4 = red.transform_queries(Q, 4)
    np.testing.assert_allclose(Zd_4, E @ Vt[1:5].T, atol=1e-12)
    np.testing.assert_allclose(Zq_4, Q @ Vt[1:5].T, atol=1e-12)

    # Edge case: k == d returns d - 1 components gracefully.
    Zd_full = red.transform_docs(E, 12)
    Zq_full = red.transform_queries(Q, 12)
    assert Zd_full.shape == (60, 11)
    assert Zq_full.shape == (4, 11)
    np.testing.assert_allclose(Zd_full, E @ Vt[1:].T, atol=1e-12)


def test_svd_sample10_reproducible() -> None:
    E = _random_unit_embeddings(200, 16, seed=31)
    r1 = make_reducer("svd_sample10", seed=42).fit(E)
    r2 = make_reducer("svd_sample10", seed=42).fit(E)
    np.testing.assert_array_equal(r1.transform_docs(E, 8), r2.transform_docs(E, 8))


def test_reducer_error_handling() -> None:
    with pytest.raises(ValueError, match="Unknown reduction method"):
        make_reducer("unknown")

    svd_red = make_reducer("svd")
    with pytest.raises(RuntimeError, match="must be fitted"):
        svd_red.transform_docs(np.ones((4, 4)), k=2)

    E = _random_unit_embeddings(10, 4, seed=0)
    svd_red.fit(E)
    with pytest.raises(ValueError):
        svd_red.transform_docs(E, k=5)

    sigma = svd_spectrum(E)
    assert energy_ratio(sigma, 0) == 0.0
    assert energy_ratio(sigma, 4) == pytest.approx(1.0)
    assert recon_rel_err(sigma, 4) == pytest.approx(0.0, abs=1e-7)
    assert recon_rel_err(sigma, 0) == pytest.approx(1.0)
