"""Pembuatan seluruh figure hasil eksperimen (kontrak output Bagian 6).

Modul ini hanya membaca CSV di ``results/`` dan menulis PNG ke ``figures/``.
Tidak ada angka hasil yang di-hardcode: semua nilai dibaca dari CSV, dan
konstanta numerik yang ada hanyalah parameter visual (lebar gambar, dpi,
ambang garis bantu energi) yang memang ditentukan oleh kontrak output.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")  # backend non-interaktif agar bisa jalan tanpa display

import matplotlib.pyplot as plt
from matplotlib import ticker
import numpy as np
import pandas as pd
from pathlib import Path
from string import ascii_lowercase

# --- Parameter visual (kontrak output Bagian 6) ---
_CM_PER_INCH = 2.54
_SINGLE_COL_CM = 8.5  # lebar 1 kolom IEEE
_DOUBLE_COL_CM = 17.0  # lebar 2 kolom IEEE (khusus fig_recall_vs_k)
_DPI = 300

# Nama-nama figure yang wajib dihasilkan (urutan tetap).
_FIGURE_NAMES = [
    "fig_spectrum.png",
    "fig_energy.png",
    "fig_recall_vs_k.png",
    "fig_ndcg_vs_k.png",
    "fig_energy_vs_recall.png",
    "fig_tradeoff.png",
    "fig_extra_bge.png",
]

# Urutan model yang diharapkan pada panel gambar.
_PREFERRED_MODELS = ["minilm", "bge-base"]

# Gaya per metode: warna abu-abu/hitam + marker berbeda + linestyle berbeda
# supaya tetap terbaca saat dicetak hitam-putih.
_METHOD_STYLES = {
    "full":         {"marker": "",  "linestyle": "-",  "color": "0.0"},
    "svd":          {"marker": "o", "linestyle": "-",  "color": "0.0"},
    "naive":        {"marker": "s", "linestyle": "--", "color": "0.0"},
    "random":       {"marker": "^", "linestyle": "-.", "color": "0.0"},
    "svd_centered": {"marker": "D", "linestyle": "--", "color": "0.0"},
    "svd_sample10": {"marker": "v", "linestyle": "-.", "color": "0.0"},
    "svd_droptop":  {"marker": "*", "linestyle": "--", "color": "0.0"},
}

# Gaya per model pada figure yang menampilkan kedua model sekaligus.
_MODEL_STYLES = {
    "minilm":   {"marker": "o", "linestyle": "-",  "color": "0.0"},
    "bge-base": {"marker": "s", "linestyle": "--", "color": "0.4"},
}

_LABEL_METRIC = {
    "recall@10": "Recall@10",
    "ndcg@10": "nDCG@10",
}

# Ambang garis bantu rasio energi (kontrak output Bagian 6).
_ENERGY_THRESHOLDS = (0.90, 0.95, 0.99)


def _configure_rc() -> None:
    """Font minimal 8 pt pada ukuran cetak agar tetap terbaca."""
    plt.rcParams.update(
        {
            "font.size": 8,
            "axes.labelsize": 8,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "axes.linewidth": 0.6,
            "lines.linewidth": 1.0,
            "lines.markersize": 3.5,
        }
    )


def _figsize_cm(width_cm: float, height_cm: float) -> tuple[float, float]:
    return (width_cm / _CM_PER_INCH, height_cm / _CM_PER_INCH)


def _save(fig: plt.Figure, path: Path) -> None:
    fig.savefig(path, dpi=_DPI, bbox_inches="tight")
    plt.close(fig)


def _set_log2_k_ticks(ax: plt.Axes, ks: list[int]) -> None:
    """Tick sumbu-x skala log2 tepat di nilai k grid, label angka biasa.

    Karena grid k memuat nilai yang saling berdekatan pada skala log2 (mis.
    384 dan 512), label diputar 90 derajat dan diberi jarak vertikal selang-seling
    bila label berdekatan tetap saling menimpa.
    """
    ax.set_xscale("log", base=2)
    ax.set_xticks(ks)
    ax.set_xticklabels(
        [str(int(k)) for k in ks],
        rotation=90,
        ha="center",
        rotation_mode="anchor",
    )
    ax.xaxis.set_minor_locator(ticker.NullLocator())
    _stagger_xticklabels_if_crowded(ax)


def _stagger_xticklabels_if_crowded(ax: plt.Axes) -> None:
    """Pindahkan label tick selang-seling ke bawah bila saling menimpa horizontal."""
    labels = [t for t in ax.get_xticklabels() if t.get_text()]
    if len(labels) < 2:
        return
    ax.figure.canvas.draw()
    boxes = [t.get_window_extent() for t in labels]
    crowded = any(boxes[i].x1 > boxes[i + 1].x0 for i in range(len(boxes) - 1))
    if not crowded:
        return
    h = max(b.height for b in boxes)
    inv = ax.transData.inverted()
    dy = inv.transform((0.0, -1.2 * h))[1] - inv.transform((0.0, 0.0))[1]
    for i, lab in enumerate(labels):
        if i % 2 == 1:
            x, y = lab.get_position()
            lab.set_position((x, y + dy))


def _read_table(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    for col in [
        "k",
        "recall@10",
        "ndcg@10",
        "recall@100",
        "storage_mb",
        "latency_ms",
        "energy_ratio",
        "recon_rel_err",
        "recall@10_std",
        "ndcg@10_std",
    ]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def _models(df: pd.DataFrame) -> list[str]:
    found = set(df["model"].dropna().astype(str).unique())
    ordered = [m for m in _PREFERRED_MODELS if m in found]
    extra = sorted(found - set(_PREFERRED_MODELS))
    return ordered + extra


def _read_spectra(results_dir: Path, models: list[str]) -> dict[str, pd.DataFrame]:
    spectra: dict[str, pd.DataFrame] = {}
    for model in models:
        path = results_dir / f"spectrum_{model}.csv"
        if not path.exists():
            continue
        spec = pd.read_csv(path)
        for col in ("i", "sigma", "energy", "cum_energy"):
            if col in spec.columns:
                spec[col] = pd.to_numeric(spec[col], errors="coerce")
        spectra[model] = spec
    return spectra


# --------------------------------------------------------------------------- #
# Masing-masing figure
# --------------------------------------------------------------------------- #


def _fig_spectrum(figures_dir: Path, spectra: dict[str, pd.DataFrame]) -> None:
    fig = plt.figure(figsize=_figsize_cm(_SINGLE_COL_CM, _SINGLE_COL_CM * 0.75))
    ax = fig.add_subplot(111)
    for model, spec in spectra.items():
        style = _MODEL_STYLES.get(model, {"marker": "", "linestyle": "-", "color": "0.0"})
        x = spec["i"].to_numpy()
        y = spec["sigma"].to_numpy()
        ax.plot(
            x,
            y,
            label=model,
            marker=style["marker"],
            linestyle=style["linestyle"],
            color=style["color"],
            markevery=max(1, len(x) // 24),
        )
    ax.set_yscale("log")
    ax.set_xlabel("Komponen ($i$)")
    ax.set_ylabel("Nilai singular ($\\sigma_i$)")
    ax.legend(loc="upper right")
    _save(fig, figures_dir / "fig_spectrum.png")


def _fig_energy(figures_dir: Path, spectra: dict[str, pd.DataFrame]) -> None:
    fig = plt.figure(figsize=_figsize_cm(_SINGLE_COL_CM, _SINGLE_COL_CM * 0.75))
    ax = fig.add_subplot(111)
    for model, spec in spectra.items():
        style = _MODEL_STYLES.get(model, {"marker": "", "linestyle": "-", "color": "0.0"})
        k = spec["i"].to_numpy() + 1
        y = spec["cum_energy"].to_numpy()
        ax.plot(
            k,
            y,
            label=model,
            marker=style["marker"],
            linestyle=style["linestyle"],
            color=style["color"],
            markevery=max(1, len(k) // 24),
        )
    for thresh in _ENERGY_THRESHOLDS:
        ax.axhline(thresh, color="0.5", linestyle=":", linewidth=0.7)
        ax.text(
            0.01,
            thresh,
            f"{int(round(thresh * 100))}%",
            transform=ax.transAxes,
            va="bottom",
            ha="left",
            fontsize=8,
            color="0.4",
        )
    ax.set_xscale("log", base=2)
    ax.set_xlabel("$k$ (banyak komponen)")
    ax.set_ylabel("Rasio energi kumulatif")
    ax.set_ylim(0.0, 1.05)
    ax.legend(loc="lower right")
    _save(fig, figures_dir / "fig_energy.png")


def _draw_method_vs_k(
    ax: plt.Axes, df: pd.DataFrame, model: str, metric: str, std_col: str, panel_label: str
) -> None:
    mdf = df[df["model"] == model]

    full = mdf[mdf["method"] == "full"]
    full_val = float(full[metric].iloc[0]) if len(full) else None
    if full_val is not None and np.isfinite(full_val):
        ax.axhline(full_val, color="0.4", linestyle="-", linewidth=0.8)

    for method in ("svd", "naive", "random"):
        sub = mdf[mdf["method"] == method].sort_values("k")
        if sub.empty:
            continue
        style = _METHOD_STYLES.get(method, {"marker": "", "linestyle": "-", "color": "0.0"})
        k = sub["k"].to_numpy()
        y = sub[metric].to_numpy()
        yerr = None
        if method == "random" and std_col in sub.columns:
            err = sub[std_col].to_numpy()
            if np.any(np.isfinite(err)):
                yerr = np.where(np.isfinite(err), err, 0.0)
        ax.errorbar(
            k,
            y,
            yerr=yerr,
            label=method,
            marker=style["marker"],
            linestyle=style["linestyle"],
            color=style["color"],
            capsize=2,
        )

    if full_val is not None and np.isfinite(full_val):
        ax.plot([], [], label="full", linestyle="-", color="0.4")

    ks = sorted(mdf["k"].dropna().astype(float).unique())
    _set_log2_k_ticks(ax, [int(kk) for kk in ks])
    ax.set_xlabel("$k$")
    ax.set_ylabel(_LABEL_METRIC.get(metric, metric))
    ax.set_title(panel_label, loc="left", fontsize=8, fontweight="bold", pad=2)
    ax.legend(loc="lower right")


def _method_vs_k_panels(
    figures_dir: Path,
    df: pd.DataFrame,
    models: list[str],
    metric: str,
    std_col: str,
    filename: str,
    wide: bool,
) -> None:
    n = len(models)
    if wide:
        nrows, ncols = 1, n
        width_cm = _DOUBLE_COL_CM
        height_cm = _DOUBLE_COL_CM * 0.5
    else:
        nrows, ncols = n, 1
        width_cm = _SINGLE_COL_CM
        height_cm = _SINGLE_COL_CM * 0.85 * max(1, n)
    fig, axes = plt.subplots(
        nrows, ncols, figsize=_figsize_cm(width_cm, height_cm), squeeze=False
    )
    for idx, model in enumerate(models):
        letter = ascii_lowercase[idx] if idx < len(ascii_lowercase) else str(idx + 1)
        _draw_method_vs_k(axes.flat[idx], df, model, metric, std_col, f"({letter}) {model}")
    for extra in range(len(models), axes.size):
        axes.flat[extra].set_visible(False)
    fig.tight_layout()
    _save(fig, figures_dir / filename)


def _fig_energy_vs_recall(figures_dir: Path, metrics: pd.DataFrame, models: list[str]) -> None:
    fig = plt.figure(figsize=_figsize_cm(_SINGLE_COL_CM, _SINGLE_COL_CM * 0.75))
    ax = fig.add_subplot(111)
    for model in models:
        mdf = metrics[metrics["model"] == model]
        full = mdf[mdf["method"] == "full"]["recall@10"]
        if full.empty:
            continue
        full_val = float(full.iloc[0])
        svd = mdf[mdf["method"] == "svd"].sort_values("k")
        if svd.empty:
            continue
        x = svd["energy_ratio"].to_numpy()
        y = svd["recall@10"].to_numpy() / full_val
        style = _MODEL_STYLES.get(model, {"marker": "o", "linestyle": "-", "color": "0.0"})
        ax.plot(x, y, label=model, marker=style["marker"], linestyle=style["linestyle"], color=style["color"])
    ax.set_xlabel("Rasio energi ($\\sum_{i \\leq k} \\sigma_i^2 / \\sum_i \\sigma_i^2$)")
    ax.set_ylabel("Recall@10 relatif terhadap full")
    ax.legend(loc="upper left")
    _save(fig, figures_dir / "fig_energy_vs_recall.png")


def _fig_tradeoff(figures_dir: Path, metrics: pd.DataFrame, models: list[str]) -> None:
    fig = plt.figure(figsize=_figsize_cm(_SINGLE_COL_CM, _SINGLE_COL_CM * 0.75))
    ax = fig.add_subplot(111)
    for model in models:
        mdf = metrics[metrics["model"] == model]
        svd = mdf[mdf["method"] == "svd"].sort_values("k")
        if svd.empty:
            continue
        x = svd["storage_mb"].to_numpy()
        y = svd["recall@10"].to_numpy()
        style = _MODEL_STYLES.get(model, {"marker": "o", "linestyle": "-", "color": "0.0"})
        ax.plot(x, y, label=model, marker=style["marker"], linestyle=style["linestyle"], color=style["color"])
    ax.set_xlabel("Penyimpanan (MB)")
    ax.set_ylabel("Recall@10")
    ax.legend(loc="upper left")
    _save(fig, figures_dir / "fig_tradeoff.png")


def _fig_extra_bge(figures_dir: Path, metrics: pd.DataFrame) -> None:
    fig = plt.figure(figsize=_figsize_cm(_SINGLE_COL_CM, _SINGLE_COL_CM * 0.75))
    ax = fig.add_subplot(111)
    model = "bge-base"
    mdf = metrics[metrics["model"] == model]
    for method in ("svd", "svd_centered", "svd_sample10", "svd_droptop"):
        sub = mdf[mdf["method"] == method].sort_values("k")
        if sub.empty:
            continue
        style = _METHOD_STYLES.get(method, {"marker": "", "linestyle": "-", "color": "0.0"})
        ax.plot(
            sub["k"].to_numpy(),
            sub["recall@10"].to_numpy(),
            label=method,
            marker=style["marker"],
            linestyle=style["linestyle"],
            color=style["color"],
        )
    ks = sorted(mdf["k"].dropna().astype(float).unique())
    _set_log2_k_ticks(ax, [int(kk) for kk in ks])
    ax.set_xlabel("$k$")
    ax.set_ylabel("Recall@10")
    ax.legend(loc="lower right")
    _save(fig, figures_dir / "fig_extra_bge.png")


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #


def make_all(results_dir, figures_dir) -> list[str]:
    """Membaca CSV di ``results_dir`` dan menulis ketujuh figure ke ``figures_dir``.

    Parameters
    ----------
    results_dir : str or Path
        Folder berisi ``metrics.csv``, ``metrics_summary.csv``, dan
        ``spectrum_{model}.csv`` (skema Bagian 6 kontrak output).
    figures_dir : str or Path
        Folder tujuan untuk menyimpan ketujuh PNG.

    Returns
    -------
    list[str]
        Path absolut ketujuh file PNG yang ditulis.
    """
    results_dir = Path(results_dir)
    figures_dir = Path(figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)
    _configure_rc()

    metrics_path = results_dir / "metrics.csv"
    summary_path = results_dir / "metrics_summary.csv"
    if not metrics_path.exists():
        raise FileNotFoundError(f"File tidak ditemukan: {metrics_path}")
    if not summary_path.exists():
        raise FileNotFoundError(f"File tidak ditemukan: {summary_path}")

    metrics = _read_table(metrics_path)
    summary = _read_table(summary_path)
    models = _models(metrics)
    spectra = _read_spectra(results_dir, models)

    _fig_spectrum(figures_dir, spectra)
    _fig_energy(figures_dir, spectra)
    _method_vs_k_panels(figures_dir, summary, models, "recall@10", "recall@10_std", "fig_recall_vs_k.png", wide=True)
    _method_vs_k_panels(figures_dir, summary, models, "ndcg@10", "ndcg@10_std", "fig_ndcg_vs_k.png", wide=False)
    _fig_energy_vs_recall(figures_dir, metrics, models)
    _fig_tradeoff(figures_dir, metrics, models)
    _fig_extra_bge(figures_dir, metrics)

    return [str(figures_dir / name) for name in _FIGURE_NAMES]
