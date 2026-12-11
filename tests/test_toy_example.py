"""Tests reproducing the Section 7 toy example to 3 decimal places."""

from __future__ import annotations

import numpy as np
import pytest

from svdrag.reduce import (
    energy_ratio,
    make_reducer,
    recon_frob_err,
    recon_rel_err,
    svd_spectrum,
)
from svdrag.retrieve import cosine_similarity

E_TOY = np.array(
    [
        [0.9, 0.8, 0.1],
        [0.8, 0.9, 0.0],
        [0.9, 0.3, 0.0],
        [0.1, 0.4, 0.9],
    ],
    dtype=np.float64,
)
Q_TOY = np.array([0.9, 0.7, 0.0], dtype=np.float64)


def test_toy_singular_values_and_eigenvalues() -> None:
    sigma = svd_spectrum(E_TOY)
    eigvals = sigma**2

    np.testing.assert_allclose(sigma, [1.954, 0.914, 0.370], atol=5e-4)
    np.testing.assert_allclose(eigvals, [3.818, 0.836, 0.137], atol=5e-4)


def test_toy_reconstruction_error_and_energy() -> None:
    sigma = svd_spectrum(E_TOY)

    assert recon_frob_err(sigma, 2) == pytest.approx(0.370, abs=5e-4)
    assert recon_frob_err(sigma, 1) == pytest.approx(0.986, abs=5e-4)

    cum_energy = [energy_ratio(sigma, k) for k in (1, 2, 3)]
    np.testing.assert_allclose(cum_energy, [0.797, 0.971, 1.000], atol=5e-4)

    # Check exact identity: energy_ratio + recon_rel_err^2 == 1.0
    e_norm = float(np.linalg.norm(E_TOY, ord="fro"))
    for k in (1, 2, 3):
        er = energy_ratio(sigma, k)
        rre = recon_rel_err(sigma, k)
        assert er + rre**2 == pytest.approx(1.0, abs=1e-12)
        assert rre == pytest.approx(recon_frob_err(sigma, k) / e_norm, abs=1e-12)


def test_toy_cosine_full_svd_naive() -> None:
    # Full baseline (unnormalized raw vectors + regular cosine)
    full_red = make_reducer("full", normalize=False).fit(E_TOY)
    cos_full = cosine_similarity(
        full_red.transform_docs(E_TOY), full_red.transform_queries(Q_TOY)
    ).ravel()
    np.testing.assert_allclose(cos_full, [0.994, 0.983, 0.943, 0.328], atol=5e-4)

    # Truncated SVD fit once on raw E, evaluated at k=2 and k=1 with regular cosine
    svd_red = make_reducer("svd", normalize=False).fit(E_TOY)

    cos_svd_k2 = cosine_similarity(
        svd_red.transform_docs(E_TOY, k=2), svd_red.transform_queries(Q_TOY, k=2)
    ).ravel()
    np.testing.assert_allclose(cos_svd_k2, [0.995, 0.998, 0.993, 0.328], atol=5e-4)

    cos_svd_k1 = cosine_similarity(
        svd_red.transform_docs(E_TOY, k=1), svd_red.transform_queries(Q_TOY, k=1)
    ).ravel()
    np.testing.assert_allclose(cos_svd_k1, [1.000, 1.000, 1.000, 1.000], atol=5e-4)

    # Naive truncation k=2
    naive_red = make_reducer("naive", normalize=False).fit(E_TOY)
    cos_naive_k2 = cosine_similarity(
        naive_red.transform_docs(E_TOY, k=2), naive_red.transform_queries(Q_TOY, k=2)
    ).ravel()
    np.testing.assert_allclose(cos_naive_k2, [0.998, 0.983, 0.943, 0.787], atol=5e-4)

    # Verify L2 re-normalization after projection yields identical dot-product cosine
    svd_norm = make_reducer("svd", normalize=True).fit(E_TOY)
    dot_svd_k2 = svd_norm.transform_docs(E_TOY, k=2) @ svd_norm.transform_queries(
        Q_TOY, k=2
    )
    np.testing.assert_allclose(dot_svd_k2, cos_svd_k2, atol=1e-12)
