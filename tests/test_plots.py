"""Tes kecil untuk plots.make_all: menulis CSV dummy lalu memastikan 7 PNG tercipta.

Data dibangkitkan acak di dalam tes (tidak ada angka hasil sungguhan) dan tes
berjalan offline tanpa GPU.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from svdrag.plots import make_all, _set_log2_k_ticks  # noqa: E402

_EXPECTED_FIGURES = {
    "fig_spectrum.png",
    "fig_energy.png",
    "fig_recall_vs_k.png",
    "fig_ndcg_vs_k.png",
    "fig_energy_vs_recall.png",
    "fig_tradeoff.png",
    "fig_extra_bge.png",
}

_MODEL_DIMS = {"minilm": 384, "bge-base": 768}
_K_GRID = (16, 32, 64, 128, 256, 384, 512, 768)
_RANDOM_SEEDS = (42, 43, 44, 45, 46)
_N_DOCS = 2000


def _ks_for(d: int) -> list[int]:
    return [k for k in _K_GRID if k <= d]


def _make_spectrum(rng: np.random.Generator, d: int) -> tuple[np.ndarray, np.ndarray]:
    i = np.arange(d)
    sigma = np.exp(-i / (d / 6.0)) * (1.0 + 0.03 * rng.standard_normal(d))
    sigma = np.clip(sigma, 0.0, None)
    sigma[0] = max(sigma[0], 1.0)
    energy = sigma**2
    cum_energy = np.cumsum(energy) / np.sum(energy)
    return sigma, cum_energy


def _write_dummy_results(results_dir: Path) -> None:
    results_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)

    metric_rows: list[dict] = []
    summary_rows: list[dict] = []

    for model, d in _MODEL_DIMS.items():
        sigma, cum_energy = _make_spectrum(rng, d)
        pd.DataFrame({"i": np.arange(d), "sigma": sigma, "energy": sigma**2, "cum_energy": cum_energy}).to_csv(
            results_dir / f"spectrum_{model}.csv", index=False
        )

        full_recall = float(np.clip(0.90 + 0.03 * rng.standard_normal(), 0.80, 0.99))
        full_ndcg = float(np.clip(0.88 + 0.03 * rng.standard_normal(), 0.78, 0.98))
        full_r100 = float(np.clip(0.95 + 0.02 * rng.standard_normal(), 0.85, 1.0))
        full_storage = _N_DOCS * d * 4 / 1e6

        metric_rows.append(
            dict(
                model=model,
                method="full",
                k=d,
                seed="",
                **{"recall@10": full_recall, "ndcg@10": full_ndcg, "recall@100": full_r100,
                   "storage_mb": full_storage, "latency_ms": 1.0 + rng.standard_normal(),
                   "energy_ratio": np.nan, "recon_rel_err": np.nan},
            )
        )
        summary_rows.append(metric_rows[-1].copy())
        summary_rows[-1].update({"recall@10_std": np.nan, "ndcg@10_std": np.nan})

        for k in _ks_for(d):
            e = float(cum_energy[k - 1])
            recon = float(np.sqrt(max(0.0, 1.0 - e)))

            svd_recall = float(np.clip(full_recall * (0.55 + 0.45 * e) + 0.01 * rng.standard_normal(), 0.0, 1.0))
            svd_ndcg = float(np.clip(full_ndcg * (0.55 + 0.45 * e) + 0.01 * rng.standard_normal(), 0.0, 1.0))
            naive_recall = float(np.clip(full_recall * (0.25 + 0.65 * k / d) + 0.02 * rng.standard_normal(), 0.0, 1.0))
            naive_ndcg = float(np.clip(full_ndcg * (0.25 + 0.65 * k / d) + 0.02 * rng.standard_normal(), 0.0, 1.0))
            storage = (d * k + _N_DOCS * k) * 4 / 1e6

            for method, rec, ndcg in (("svd", svd_recall, svd_ndcg), ("naive", naive_recall, naive_ndcg)):
                row = dict(
                    model=model,
                    method=method,
                    k=k,
                    seed="",
                    **{"recall@10": rec, "ndcg@10": ndcg,
                       "recall@100": float(np.clip(rec + 0.03, 0.0, 1.0)),
                       "storage_mb": storage, "latency_ms": 1.0 + rng.standard_normal(),
                       "energy_ratio": e if method == "svd" else np.nan,
                       "recon_rel_err": recon if method == "svd" else np.nan},
                )
                metric_rows.append(row)
                summary_rows.append(row.copy())
                summary_rows[-1].update({"recall@10_std": np.nan, "ndcg@10_std": np.nan})

            random_recalls = []
            random_ndcgs = []
            for seed in _RANDOM_SEEDS:
                rr = float(np.clip(0.20 + 0.60 * k / d + 0.04 * rng.standard_normal(), 0.0, 1.0))
                rn = float(np.clip(0.18 + 0.58 * k / d + 0.04 * rng.standard_normal(), 0.0, 1.0))
                random_recalls.append(rr)
                random_ndcgs.append(rn)
                metric_rows.append(
                    dict(
                        model=model,
                        method="random",
                        k=k,
                        seed=seed,
                        **{"recall@10": rr, "ndcg@10": rn,
                           "recall@100": float(np.clip(rr + 0.03, 0.0, 1.0)),
                           "storage_mb": storage, "latency_ms": 1.0 + rng.standard_normal(),
                           "energy_ratio": np.nan, "recon_rel_err": np.nan},
                    )
                )
            summary_rows.append(
                dict(
                    model=model,
                    method="random",
                    k=k,
                    seed="",
                    **{"recall@10": float(np.mean(random_recalls)),
                       "ndcg@10": float(np.mean(random_ndcgs)),
                       "recall@100": float(np.mean(random_recalls) + 0.03),
                       "storage_mb": storage, "latency_ms": 1.0,
                       "energy_ratio": np.nan, "recon_rel_err": np.nan,
                       "recall@10_std": float(np.std(random_recalls)),
                       "ndcg@10_std": float(np.std(random_ndcgs))},
                )
            )

            if model == "bge-base":
                for method in ("svd_centered", "svd_sample10", "svd_droptop"):
                    rec = float(np.clip(full_recall * (0.45 + 0.50 * e) + 0.02 * rng.standard_normal(), 0.0, 1.0))
                    row = dict(
                        model=model,
                        method=method,
                        k=k,
                        seed="",
                        **{"recall@10": rec, "ndcg@10": float(np.clip(rec - 0.02, 0.0, 1.0)),
                           "recall@100": float(np.clip(rec + 0.03, 0.0, 1.0)),
                           "storage_mb": storage, "latency_ms": 1.0 + rng.standard_normal(),
                           "energy_ratio": e, "recon_rel_err": recon},
                    )
                    metric_rows.append(row)
                    summary_rows.append(row.copy())
                    summary_rows[-1].update({"recall@10_std": np.nan, "ndcg@10_std": np.nan})

    pd.DataFrame(metric_rows).to_csv(results_dir / "metrics.csv", index=False)
    pd.DataFrame(summary_rows).to_csv(results_dir / "metrics_summary.csv", index=False)


def test_log2_k_ticks_are_plain_integers() -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots()
    try:
        _set_log2_k_ticks(ax, [16, 32, 64, 128, 256, 384, 512, 768])
        assert ax.get_xscale() == "log"
        labels = [t.get_text() for t in ax.get_xticklabels()]
        assert labels == ["16", "32", "64", "128", "256", "\n384", "512", "\n768"]
    finally:
        plt.close(fig)


def test_log2_k_ticks_non_power_of_two_on_second_line() -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(3.35, 2.6))
    try:
        _set_log2_k_ticks(ax, [16, 32, 64, 128, 256, 384, 512, 768])
        fig.canvas.draw()
        first_row: list[float] = []
        second_row: list[float] = []
        for t in ax.get_xticklabels():
            text = t.get_text()
            if not text.strip():
                continue
            bbox = t.get_window_extent()
            center = (bbox.y0 + bbox.y1) / 2.0
            (second_row if text.startswith("\n") else first_row).append(center)
        assert first_row, "harus ada label pangkat dua di baris pertama"
        assert second_row, "harus ada label non-pangkat-dua di baris kedua"
        assert max(second_row) < min(first_row), "label baris kedua harus di bawah baris pertama"
    finally:
        plt.close(fig)


def test_make_all_creates_seven_pngs(tmp_path: Path) -> None:
    results_dir = tmp_path / "results"
    figures_dir = tmp_path / "figures"
    _write_dummy_results(results_dir)

    written = make_all(results_dir, figures_dir)

    assert len(written) == 7
    created = {Path(p).name for p in figures_dir.glob("*.png")}
    assert created == _EXPECTED_FIGURES
    for name in _EXPECTED_FIGURES:
        assert (figures_dir / name).exists()
        assert (figures_dir / name).stat().st_size > 0
