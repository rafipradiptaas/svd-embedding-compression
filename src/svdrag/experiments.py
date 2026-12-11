"""Experiment orchestration and output serialization for svdrag.

Implements the evaluation grids (Section 4.5) and output file contracts
(Section 6) on top of the core svdrag modules (Section 5).
"""

from __future__ import annotations

import csv
from datetime import datetime, timezone
import importlib.metadata
import inspect
import json
import logging
from pathlib import Path
import platform
import time
from typing import Any

import numpy as np
import pandas as pd
import yaml

logger = logging.getLogger("svdrag.experiments")

METRICS_COLUMNS: list[str] = [
    "model",
    "method",
    "k",
    "seed",
    "recall@10",
    "ndcg@10",
    "recall@100",
    "storage_mb",
    "latency_ms",
    "energy_ratio",
    "recon_rel_err",
]

SUMMARY_COLUMNS: list[str] = [
    *METRICS_COLUMNS,
    "recall@10_std",
    "ndcg@10_std",
]

SPECTRUM_COLUMNS: list[str] = ["i", "sigma", "energy", "cum_energy"]

KNEE_COLUMNS: list[str] = ["model", "method", "threshold", "k_min"]

EXPECTED_FIGURES: list[str] = [
    "fig_spectrum.png",
    "fig_energy.png",
    "fig_recall_vs_k.png",
    "fig_ndcg_vs_k.png",
    "fig_energy_vs_recall.png",
    "fig_tradeoff.png",
    "fig_extra_bge.png",
]

DEFAULT_METHOD_ORDER: list[str] = [
    "full",
    "svd",
    "naive",
    "random",
    "svd_centered",
    "svd_sample10",
    "svd_droptop",
]


def setup_logging(verbose: bool = False) -> None:
    """Configure basic structured logging for CLI scripts."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


def load_config(config_path: str | Path = "config.yaml") -> dict[str, Any]:
    """Load YAML experiment configuration."""
    path = Path(config_path)
    with path.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    if not isinstance(cfg, dict):
        raise ValueError(f"Invalid config file: {path}")
    return cfg


def resolve_paths(cfg: dict[str, Any], smoke: bool = False) -> dict[str, Path]:
    """Resolve cache, results, and figures directories for normal or smoke mode."""
    section = cfg.get("smoke", {}) if smoke else cfg.get("paths", {})
    default_cache = "cache/smoke" if smoke else "cache"
    default_results = "results_smoke" if smoke else "results"
    default_figures = "figures_smoke" if smoke else "figures"
    return {
        "cache_dir": Path(section.get("cache_dir", default_cache)),
        "results_dir": Path(section.get("results_dir", default_results)),
        "figures_dir": Path(section.get("figures_dir", default_figures)),
    }


def get_model_specs(cfg: dict[str, Any], smoke: bool = False) -> dict[str, dict[str, Any]]:
    """Return ordered model specification mapping for normal or smoke mode."""
    if smoke and "models" in cfg.get("smoke", {}):
        return dict(cfg["smoke"]["models"])
    return dict(cfg.get("models", {}))


def resolve_device(
    requested: str = "auto",
    probe_torch: bool = True,
) -> tuple[str, str | None]:
    """Resolve compute device: auto -> cuda -> mps -> cpu.

    Returns (device_str, gpu_name_or_none).
    """
    req = (requested or "auto").strip().lower()
    if not probe_torch:
        return ("cpu" if req == "auto" else req, None)

    try:
        import torch  # type: ignore[import-not-found]
    except ImportError:
        return ("cpu" if req == "auto" else req, None)

    if req == "auto":
        if torch.cuda.is_available():
            return ("cuda", torch.cuda.get_device_name(0))
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return ("mps", "Apple Silicon MPS")
        return ("cpu", None)

    if req.startswith("cuda") and torch.cuda.is_available():
        idx = 0
        if ":" in req:
            try:
                idx = int(req.split(":", 1)[1])
            except ValueError:
                idx = 0
        return (req, torch.cuda.get_device_name(idx))

    if req == "mps":
        return ("mps", "Apple Silicon MPS")

    return (req, None)


def valid_k_grid(d: int, k_grid: list[int]) -> list[int]:
    """Return valid compression dimensions k <= d (always including d), descending."""
    ks = {int(k) for k in k_grid if 1 <= int(k) <= d}
    ks.add(int(d))
    return sorted(ks, reverse=True)


def _embedding_dir(cache_dir: Path, model_slug: str) -> Path:
    """Canonical cache directory for a model's embeddings and ID ordering."""
    return cache_dir / "embeddings" / model_slug


def _find_cached_embedding_dir(cache_dir: Path, model_slug: str) -> Path | None:
    """Locate cached corpus.npy and queries.npy for model_slug."""
    candidates = [
        cache_dir / "embeddings" / model_slug,
        cache_dir / model_slug,
    ]
    for cand in candidates:
        if (cand / "corpus.npy").is_file() and (cand / "queries.npy").is_file():
            return cand
    return None


def _save_json(data: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2, ensure_ascii=False)


def _load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _format_cell(val: Any, integer: bool = False) -> str:
    """Format a scalar value for CSV output without trailing '.0' on integers."""
    if val is None:
        return ""
    if isinstance(val, str):
        return val
    if isinstance(val, (float, np.floating)) and np.isnan(val):
        return ""
    try:
        if pd.isna(val):
            return ""
    except (TypeError, ValueError):
        pass
    if integer:
        return str(int(round(float(val))))
    if isinstance(val, (int, np.integer)):
        return str(int(val))
    return str(float(val))


def _sort_key_dataframe(
    df: pd.DataFrame,
    model_order: list[str] | None = None,
    method_order: list[str] | None = None,
) -> pd.DataFrame:
    """Sort metrics/summary DataFrame deterministically by model, method, k desc, seed asc."""
    if df.empty:
        return df.copy()
    models = model_order or ["minilm", "bge-base"]
    methods = method_order or DEFAULT_METHOD_ORDER
    model_rank = {m: i for i, m in enumerate(models)}
    method_rank = {m: i for i, m in enumerate(methods)}

    out = df.copy()
    out["_m_rank"] = out["model"].map(lambda x: model_rank.get(str(x), 999))
    out["_meth_rank"] = out["method"].map(lambda x: method_rank.get(str(x), 999))
    out["_k_sort"] = pd.to_numeric(out["k"], errors="coerce").fillna(-1)
    out["_seed_sort"] = pd.to_numeric(out["seed"], errors="coerce").fillna(-1)
    out = out.sort_values(
        by=["_m_rank", "model", "_meth_rank", "method", "_k_sort", "_seed_sort"],
        ascending=[True, True, True, True, False, True],
        kind="mergesort",
    ).drop(columns=["_m_rank", "_meth_rank", "_k_sort", "_seed_sort"])
    return out.reset_index(drop=True)


def write_metrics_csv(df: pd.DataFrame, path: Path) -> None:
    """Write results/metrics.csv matching Section 6 schema exactly."""
    path.parent.mkdir(parents=True, exist_ok=True)
    ordered = _sort_key_dataframe(df)
    int_cols = {"k", "seed"}
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=METRICS_COLUMNS)
        writer.writeheader()
        for _, row in ordered.iterrows():
            writer.writerow(
                {
                    col: _format_cell(row.get(col), integer=(col in int_cols))
                    for col in METRICS_COLUMNS
                }
            )


def write_summary_csv(df: pd.DataFrame, path: Path) -> None:
    """Write results/metrics_summary.csv matching Section 6 schema exactly."""
    path.parent.mkdir(parents=True, exist_ok=True)
    ordered = _sort_key_dataframe(df)
    int_cols = {"k", "seed"}
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=SUMMARY_COLUMNS)
        writer.writeheader()
        for _, row in ordered.iterrows():
            writer.writerow(
                {
                    col: _format_cell(row.get(col), integer=(col in int_cols))
                    for col in SUMMARY_COLUMNS
                }
            )


def write_knee_points_csv(df: pd.DataFrame, path: Path) -> None:
    """Write results/knee_points.csv matching Section 6 schema exactly."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=KNEE_COLUMNS)
        writer.writeheader()
        for _, row in df.iterrows():
            writer.writerow(
                {
                    "model": _format_cell(row.get("model")),
                    "method": _format_cell(row.get("method")),
                    "threshold": _format_cell(row.get("threshold")),
                    "k_min": _format_cell(row.get("k_min"), integer=True),
                }
            )


def write_spectrum_csv(
    sigma: np.ndarray,
    path: Path,
    energy_ratio_fn: Any | None = None,
) -> pd.DataFrame:
    """Write results/spectrum_{model}.csv with columns i,sigma,energy,cum_energy."""
    sigma_arr = np.asarray(sigma, dtype=np.float64).ravel()
    sigma_sq = sigma_arr**2
    total_energy = float(np.sum(sigma_sq))
    if total_energy > 0.0:
        energy = sigma_sq / total_energy
    else:
        energy = np.zeros_like(sigma_sq)

    if energy_ratio_fn is not None:
        cum_energy = np.array(
            [float(energy_ratio_fn(sigma_arr, i)) for i in range(1, len(sigma_arr) + 1)],
            dtype=np.float64,
        )
    else:
        cum_energy = np.cumsum(energy)

    rows = [
        {
            "i": i,
            "sigma": float(sigma_arr[i - 1]),
            "energy": float(energy[i - 1]),
            "cum_energy": float(cum_energy[i - 1]),
        }
        for i in range(1, len(sigma_arr) + 1)
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=SPECTRUM_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "i": str(row["i"]),
                    "sigma": _format_cell(row["sigma"]),
                    "energy": _format_cell(row["energy"]),
                    "cum_energy": _format_cell(row["cum_energy"]),
                }
            )
    return pd.DataFrame(rows, columns=SPECTRUM_COLUMNS)


def read_metrics_csv(path: Path) -> pd.DataFrame:
    """Read an existing metrics.csv into a DataFrame with normalized columns."""
    if not path.is_file():
        return pd.DataFrame(columns=METRICS_COLUMNS)
    df = pd.read_csv(path)
    for col in METRICS_COLUMNS:
        if col not in df.columns:
            df[col] = np.nan
    return df[METRICS_COLUMNS]


def upsert_metrics(
    results_dir: Path,
    new_rows: list[dict[str, Any]],
    replace_methods: set[str],
    replace_models: set[str] | None = None,
) -> pd.DataFrame:
    """Merge new metric rows into results/metrics.csv, replacing matching scope."""
    metrics_path = results_dir / "metrics.csv"
    existing = read_metrics_csv(metrics_path)
    if not existing.empty:
        in_methods = existing["method"].astype(str).isin(replace_methods)
        if replace_models is not None:
            in_models = existing["model"].astype(str).isin(replace_models)
            mask_drop = in_methods & in_models
        else:
            mask_drop = in_methods
        existing = existing.loc[~mask_drop].copy()

    new_df = pd.DataFrame(new_rows, columns=METRICS_COLUMNS)
    if existing.empty:
        combined = new_df
    elif new_df.empty:
        combined = existing
    else:
        combined = pd.concat([existing, new_df], ignore_index=True)

    combined = _sort_key_dataframe(combined)
    write_metrics_csv(combined, metrics_path)
    return combined


def compute_metrics_summary(metrics_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate metrics over seeds (specifically random) and compute std columns."""
    if metrics_df.empty:
        return pd.DataFrame(columns=SUMMARY_COLUMNS)

    df = metrics_df.copy()
    numeric_cols = [
        "recall@10",
        "ndcg@10",
        "recall@100",
        "storage_mb",
        "latency_ms",
        "energy_ratio",
        "recon_rel_err",
    ]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["k"] = pd.to_numeric(df["k"], errors="raise").astype(int)

    summary_rows: list[dict[str, Any]] = []
    for (model, method, k), grp in df.groupby(["model", "method", "k"], sort=False):
        is_multi = len(grp) > 1
        row: dict[str, Any] = {
            "model": str(model),
            "method": str(method),
            "k": int(k),
            "seed": None,
            "recall@10": float(grp["recall@10"].mean()),
            "ndcg@10": float(grp["ndcg@10"].mean()),
            "recall@100": float(grp["recall@100"].mean()),
            "storage_mb": float(grp["storage_mb"].mean()),
            "latency_ms": float(grp["latency_ms"].mean()),
            "energy_ratio": (
                float(grp["energy_ratio"].mean())
                if grp["energy_ratio"].notna().any()
                else None
            ),
            "recon_rel_err": (
                float(grp["recon_rel_err"].mean())
                if grp["recon_rel_err"].notna().any()
                else None
            ),
            "recall@10_std": (
                float(grp["recall@10"].std(ddof=1)) if is_multi else None
            ),
            "ndcg@10_std": float(grp["ndcg@10"].std(ddof=1)) if is_multi else None,
        }
        if not is_multi:
            seed_val = grp["seed"].iloc[0]
            if pd.notna(seed_val) and str(seed_val).strip() != "":
                row["seed"] = int(float(seed_val))
        summary_rows.append(row)

    summary_df = pd.DataFrame(summary_rows, columns=SUMMARY_COLUMNS)
    return _sort_key_dataframe(summary_df)


def compute_knee_points(
    summary_df: pd.DataFrame,
    thresholds: list[float] | None = None,
) -> pd.DataFrame:
    """Compute smallest k achieving recall@10 >= threshold * full recall@10."""
    thresh_list = thresholds or [0.90, 0.95, 0.99]
    if summary_df.empty:
        return pd.DataFrame(columns=KNEE_COLUMNS)

    df = summary_df.copy()
    df["k"] = pd.to_numeric(df["k"], errors="raise").astype(int)
    df["recall@10"] = pd.to_numeric(df["recall@10"], errors="coerce")

    models_seen = list(dict.fromkeys(df["model"].astype(str).tolist()))
    method_rank = {m: i for i, m in enumerate(DEFAULT_METHOD_ORDER)}
    rows: list[dict[str, Any]] = []

    for model in models_seen:
        m_df = df[df["model"].astype(str) == model]
        full_df = m_df[m_df["method"].astype(str) == "full"]
        if full_df.empty:
            logger.warning("Missing 'full' baseline for model=%s; skipping knee points.", model)
            continue
        full_recall = float(full_df["recall@10"].iloc[0])

        methods = [
            m
            for m in dict.fromkeys(m_df["method"].astype(str).tolist())
            if m != "full"
        ]
        methods.sort(key=lambda m: (method_rank.get(m, 999), m))

        for method in methods:
            sub = m_df[m_df["method"].astype(str) == method].sort_values("k", ascending=True)
            for threshold in thresh_list:
                target = float(threshold) * full_recall
                passing = sub[sub["recall@10"] >= target - 1e-12]
                k_min = int(passing["k"].iloc[0]) if not passing.empty else None
                rows.append(
                    {
                        "model": model,
                        "method": method,
                        "threshold": float(threshold),
                        "k_min": k_min,
                    }
                )

    return pd.DataFrame(rows, columns=KNEE_COLUMNS)


def _collect_library_versions() -> dict[str, str | None]:
    packages = {
        "numpy": "numpy",
        "scipy": "scipy",
        "pandas": "pandas",
        "pyyaml": "PyYAML",
        "matplotlib": "matplotlib",
        "torch": "torch",
        "sentence_transformers": "sentence-transformers",
        "datasets": "datasets",
        "beir": "beir",
        "tqdm": "tqdm",
    }
    versions: dict[str, str | None] = {}
    for key, dist_name in packages.items():
        try:
            versions[key] = importlib.metadata.version(dist_name)
        except importlib.metadata.PackageNotFoundError:
            versions[key] = None
    return versions


def _detect_query_prefixes(cfg: dict[str, Any], smoke: bool = False) -> dict[str, str]:
    """Read query prefixes from config (preferring svdrag.embed metadata if exposed)."""
    model_specs = get_model_specs(cfg, smoke=smoke)
    prefixes = {
        slug: str(spec.get("query_prefix", ""))
        for slug, spec in model_specs.items()
    }
    if smoke:
        return prefixes

    try:
        from svdrag import embed as svdrag_embed

        embed_prefixes = getattr(svdrag_embed, "QUERY_PREFIXES", None)
        if isinstance(embed_prefixes, dict):
            for slug in prefixes:
                if slug in embed_prefixes:
                    prefixes[slug] = str(embed_prefixes[slug])
    except Exception:
        pass
    return prefixes


def update_run_info(
    results_dir: Path,
    cfg: dict[str, Any],
    stage_name: str,
    elapsed_sec: float,
    smoke: bool = False,
    device_resolved: str | None = None,
    gpu_name: str | None = None,
) -> dict[str, Any]:
    """Create or update results/run_info.json with stage timing and environment info."""
    info_path = results_dir / "run_info.json"
    existing: dict[str, Any] = _load_json(info_path) if info_path.is_file() else {}
    stage_times = dict(existing.get("stage_times_sec", {}))
    stage_times[stage_name] = round(float(elapsed_sec), 3)

    if device_resolved is None:
        device_resolved = existing.get("device_resolved")
    if gpu_name is None and "gpu_name" in existing:
        gpu_name = existing.get("gpu_name")
    if device_resolved is None:
        device_resolved, gpu_name = resolve_device(
            str(cfg.get("device", "auto")),
            probe_torch=False,
        )

    model_specs = get_model_specs(cfg, smoke=smoke)
    query_prefixes = _detect_query_prefixes(cfg, smoke=smoke)

    info: dict[str, Any] = {
        "run_date": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "smoke": bool(smoke),
        "seed": int(cfg.get("seed", 42)),
        "random_seeds": [int(s) for s in cfg.get("random_seeds", [42, 43, 44, 45, 46])],
        "device_requested": str(cfg.get("device", "auto")),
        "device_resolved": device_resolved,
        "gpu_name": gpu_name,
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "library_versions": _collect_library_versions(),
        "models": model_specs,
        "query_prefixes": query_prefixes,
        "stage_times_sec": stage_times,
    }
    _save_json(info, info_path)
    return info


def write_dataset_stats(
    results_dir: Path,
    doc_ids: list[str],
    query_ids: list[str],
    qrels: dict[str, dict[str, int]],
    doc_texts: list[str] | None = None,
    query_texts: list[str] | None = None,
    dataset_name: str = "fiqa",
    split: str = "test",
    smoke: bool = False,
) -> dict[str, Any]:
    """Compute and write results/dataset_stats.json (Section 6)."""
    n_docs = len(doc_ids)
    n_queries = len(query_ids)
    rel_counts = [
        sum(1 for rel in qrels.get(qid, {}).values() if rel > 0)
        for qid in query_ids
    ]
    total_rel = int(sum(rel_counts))
    avg_rel = float(total_rel / n_queries) if n_queries > 0 else 0.0

    avg_doc_words: float | None = None
    if doc_texts is not None and len(doc_texts) > 0:
        avg_doc_words = float(
            sum(len(t.split()) for t in doc_texts) / len(doc_texts)
        )

    avg_query_words: float | None = None
    if query_texts is not None and len(query_texts) > 0:
        avg_query_words = float(
            sum(len(t.split()) for t in query_texts) / len(query_texts)
        )

    stats: dict[str, Any] = {
        "dataset": "synthetic" if smoke else dataset_name,
        "split": split,
        "smoke": bool(smoke),
        "n_docs": n_docs,
        "n_queries": n_queries,
        "total_relevant_pairs": total_rel,
        "avg_relevant_docs_per_query": round(avg_rel, 4),
        "avg_doc_length_words": (
            round(avg_doc_words, 2) if avg_doc_words is not None else None
        ),
        "avg_query_length_words": (
            round(avg_query_words, 2) if avg_query_words is not None else None
        ),
    }
    _save_json(stats, results_dir / "dataset_stats.json")
    return stats


def _call_load_or_embed(
    embed_mod: Any,
    model_slug: str,
    cache_dir: Path,
    doc_ids: list[str],
    doc_texts: list[str],
    query_ids: list[str],
    query_texts: list[str],
    device: str,
    batch_size: int,
    force: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Invoke svdrag.embed.load_or_embed cleanly across flexible core signatures."""
    emb_dir = _embedding_dir(cache_dir, model_slug)
    if force:
        for fname in ("corpus.npy", "queries.npy"):
            for base in (emb_dir, cache_dir / model_slug):
                target = base / fname
                if target.is_file():
                    target.unlink()

    load_or_embed = getattr(embed_mod, "load_or_embed", None)
    if callable(load_or_embed):
        sig = inspect.signature(load_or_embed)
        value_map: dict[str, Any] = {
            "model_slug": model_slug,
            "model": model_slug,
            "cache_dir": cache_dir,
            "doc_texts": doc_texts,
            "corpus_texts": doc_texts,
            "docs": doc_texts,
            "corpus": doc_texts,
            "query_texts": query_texts,
            "queries": query_texts,
            "doc_ids": doc_ids,
            "corpus_ids": doc_ids,
            "query_ids": query_ids,
            "device": device,
            "batch_size": batch_size,
            "force": force,
            "overwrite": force,
            "recompute": force,
        }
        kwargs: dict[str, Any] = {}
        can_bind = True
        for name, param in sig.parameters.items():
            if param.kind in (
                inspect.Parameter.VAR_POSITIONAL,
                inspect.Parameter.VAR_KEYWORD,
            ):
                continue
            if name in value_map:
                kwargs[name] = value_map[name]
            elif param.default is inspect.Parameter.empty:
                can_bind = False
                break

        if can_bind:
            E, Q = load_or_embed(**kwargs)
            E = np.asarray(E, dtype=np.float32)
            Q = np.asarray(Q, dtype=np.float32)
            # Ensure canonical cache files and ID ordering exist for downstream CPU stages
            if _find_cached_embedding_dir(cache_dir, model_slug) is None:
                emb_dir.mkdir(parents=True, exist_ok=True)
                np.save(emb_dir / "corpus.npy", E)
                np.save(emb_dir / "queries.npy", Q)
            save_dir = _find_cached_embedding_dir(cache_dir, model_slug) or emb_dir
            if not (save_dir / "doc_ids.json").is_file() or force:
                _save_json(doc_ids, save_dir / "doc_ids.json")
            if not (save_dir / "query_ids.json").is_file() or force:
                _save_json(query_ids, save_dir / "query_ids.json")
            return E, Q

    # Fallback directly to embed_texts from Section 5 interface
    logger.info("Using embed_texts directly for %s", model_slug)
    E = np.asarray(
        embed_mod.embed_texts(
            doc_texts,
            model_slug,
            kind="doc",
            device=device,
            batch_size=batch_size,
        ),
        dtype=np.float32,
    )
    Q = np.asarray(
        embed_mod.embed_texts(
            query_texts,
            model_slug,
            kind="query",
            device=device,
            batch_size=batch_size,
        ),
        dtype=np.float32,
    )
    emb_dir.mkdir(parents=True, exist_ok=True)
    np.save(emb_dir / "corpus.npy", E)
    np.save(emb_dir / "queries.npy", Q)
    _save_json(doc_ids, emb_dir / "doc_ids.json")
    _save_json(query_ids, emb_dir / "query_ids.json")
    return E, Q


def _ensure_smoke_model_cache(
    cfg: dict[str, Any],
    cache_dir: Path,
    model_slug: str,
    d: int,
    force: bool = False,
) -> tuple[list[str], list[str], dict[str, dict[str, int]], np.ndarray, np.ndarray]:
    """Load or generate cached synthetic data + embeddings for a smoke model."""
    emb_dir = _embedding_dir(cache_dir, model_slug)
    needed = [
        emb_dir / "corpus.npy",
        emb_dir / "queries.npy",
        emb_dir / "doc_ids.json",
        emb_dir / "query_ids.json",
        emb_dir / "qrels.json",
    ]
    if not force and all(p.is_file() for p in needed):
        E = np.load(emb_dir / "corpus.npy").astype(np.float32, copy=False)
        Q = np.load(emb_dir / "queries.npy").astype(np.float32, copy=False)
        doc_ids = _load_json(emb_dir / "doc_ids.json")
        query_ids = _load_json(emb_dir / "query_ids.json")
        qrels = _load_json(emb_dir / "qrels.json")
        return doc_ids, query_ids, qrels, E, Q

    from svdrag import data as svdrag_data

    smoke_cfg = cfg.get("smoke", {})
    n_docs = int(smoke_cfg.get("n_docs", 8000))
    n_queries = int(smoke_cfg.get("n_queries", 64))
    base_seed = int(cfg.get("seed", 42))
    # Derive deterministic per-model seed so both fake models are reproducible & distinct
    model_names = list(get_model_specs(cfg, smoke=True).keys())
    offset = model_names.index(model_slug) if model_slug in model_names else 0
    seed = base_seed + offset

    logger.info(
        "Generating synthetic smoke data for %s (n_docs=%d, d=%d, n_queries=%d, seed=%d)",
        model_slug,
        n_docs,
        d,
        n_queries,
        seed,
    )
    doc_ids, query_ids, qrels, E, Q = svdrag_data.make_synthetic(
        n_docs=n_docs,
        d=d,
        n_queries=n_queries,
        seed=seed,
    )
    E = np.asarray(E, dtype=np.float32)
    Q = np.asarray(Q, dtype=np.float32)

    emb_dir.mkdir(parents=True, exist_ok=True)
    np.save(emb_dir / "corpus.npy", E)
    np.save(emb_dir / "queries.npy", Q)
    _save_json(list(doc_ids), emb_dir / "doc_ids.json")
    _save_json(list(query_ids), emb_dir / "query_ids.json")
    _save_json(qrels, emb_dir / "qrels.json")
    return list(doc_ids), list(query_ids), qrels, E, Q


def load_cached_embeddings(
    cache_dir: Path,
    model_slug: str,
) -> tuple[np.ndarray, np.ndarray, list[str] | None, list[str] | None]:
    """Load cached float32 corpus/query embeddings and optional saved ID order."""
    emb_dir = _find_cached_embedding_dir(cache_dir, model_slug)
    if emb_dir is None:
        raise FileNotFoundError(
            f"Cached embeddings not found for model '{model_slug}' under '{cache_dir}'. "
            "Run scripts/01_embed.py first."
        )
    E = np.load(emb_dir / "corpus.npy").astype(np.float32, copy=False)
    Q = np.load(emb_dir / "queries.npy").astype(np.float32, copy=False)
    doc_ids = (
        _load_json(emb_dir / "doc_ids.json")
        if (emb_dir / "doc_ids.json").is_file()
        else None
    )
    query_ids = (
        _load_json(emb_dir / "query_ids.json")
        if (emb_dir / "query_ids.json").is_file()
        else None
    )
    return E, Q, doc_ids, query_ids


def run_embed_stage(
    cfg: dict[str, Any],
    smoke: bool = False,
    force: bool = False,
) -> dict[str, Any]:
    """Stage 1: load dataset, compute dataset_stats.json, and cache embeddings."""
    t0 = time.perf_counter()
    paths = resolve_paths(cfg, smoke=smoke)
    cache_dir = paths["cache_dir"]
    results_dir = paths["results_dir"]
    cache_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    model_specs = get_model_specs(cfg, smoke=smoke)

    if smoke:
        first_stats: dict[str, Any] | None = None
        for slug, spec in model_specs.items():
            doc_ids, query_ids, qrels, E, Q = _ensure_smoke_model_cache(
                cfg=cfg,
                cache_dir=cache_dir,
                model_slug=slug,
                d=int(spec["d"]),
                force=force,
            )
            logger.info("Smoke cache ready for %s: E=%s, Q=%s", slug, E.shape, Q.shape)
            if first_stats is None:
                first_stats = write_dataset_stats(
                    results_dir=results_dir,
                    doc_ids=doc_ids,
                    query_ids=query_ids,
                    qrels=qrels,
                    doc_texts=None,
                    query_texts=None,
                    dataset_name="synthetic",
                    split="test",
                    smoke=True,
                )
        elapsed = time.perf_counter() - t0
        update_run_info(
            results_dir=results_dir,
            cfg=cfg,
            stage_name="01_embed",
            elapsed_sec=elapsed,
            smoke=True,
            device_resolved="cpu",
            gpu_name=None,
        )
        return {"elapsed_sec": elapsed, "dataset_stats": first_stats}

    from svdrag import data as svdrag_data
    from svdrag import embed as svdrag_embed

    if (
        not force
        and (results_dir / "dataset_stats.json").is_file()
        and all(_find_cached_embedding_dir(cache_dir, slug) is not None for slug in model_specs)
    ):
        logger.info(
            "Skipping embedding stage (cached embeddings and dataset_stats.json already exist)"
        )
        return {
            "elapsed_sec": time.perf_counter() - t0,
            "dataset_stats": _load_json(results_dir / "dataset_stats.json"),
        }

    device, gpu_name = resolve_device(str(cfg.get("device", "auto")), probe_torch=True)
    batch_size = int(cfg.get("batch_size", 64))
    dataset_cfg = cfg.get("dataset", {})

    logger.info("Loading FiQA dataset (cache_dir=%s)...", cache_dir)
    doc_ids, doc_texts, query_ids, query_texts, qrels = svdrag_data.load_fiqa(cache_dir)
    stats = write_dataset_stats(
        results_dir=results_dir,
        doc_ids=doc_ids,
        query_ids=query_ids,
        qrels=qrels,
        doc_texts=doc_texts,
        query_texts=query_texts,
        dataset_name=str(dataset_cfg.get("name", "fiqa")),
        split=str(dataset_cfg.get("split", "test")),
        smoke=False,
    )
    logger.info(
        "FiQA loaded: %d docs, %d queries, avg rel=%.2f",
        stats["n_docs"],
        stats["n_queries"],
        stats["avg_relevant_docs_per_query"],
    )

    for slug in model_specs:
        existing_dir = _find_cached_embedding_dir(cache_dir, slug)
        if existing_dir is not None and not force:
            logger.info("Skipping embedding for %s (already cached at %s)", slug, existing_dir)
            if not (existing_dir / "doc_ids.json").is_file():
                _save_json(doc_ids, existing_dir / "doc_ids.json")
            if not (existing_dir / "query_ids.json").is_file():
                _save_json(query_ids, existing_dir / "query_ids.json")
            continue

        logger.info("Embedding corpus & queries with %s on device=%s (batch_size=%d)...", slug, device, batch_size)
        m_t0 = time.perf_counter()
        E, Q = _call_load_or_embed(
            embed_mod=svdrag_embed,
            model_slug=slug,
            cache_dir=cache_dir,
            doc_ids=doc_ids,
            doc_texts=doc_texts,
            query_ids=query_ids,
            query_texts=query_texts,
            device=device,
            batch_size=batch_size,
            force=force,
        )
        logger.info(
            "Finished %s in %.1fs: E=%s, Q=%s",
            slug,
            time.perf_counter() - m_t0,
            E.shape,
            Q.shape,
        )

    elapsed = time.perf_counter() - t0
    update_run_info(
        results_dir=results_dir,
        cfg=cfg,
        stage_name="01_embed",
        elapsed_sec=elapsed,
        smoke=False,
        device_resolved=device,
        gpu_name=gpu_name,
    )
    return {"elapsed_sec": elapsed, "dataset_stats": stats}


def run_spectrum_stage(
    cfg: dict[str, Any],
    smoke: bool = False,
    force: bool = False,
) -> dict[str, Path]:
    """Stage 2: compute SVD singular value spectrum for each model."""
    from svdrag import reduce as svdrag_reduce

    t0 = time.perf_counter()
    paths = resolve_paths(cfg, smoke=smoke)
    cache_dir = paths["cache_dir"]
    results_dir = paths["results_dir"]
    results_dir.mkdir(parents=True, exist_ok=True)

    model_specs = get_model_specs(cfg, smoke=smoke)
    written: dict[str, Path] = {}

    for slug, spec in model_specs.items():
        out_path = results_dir / f"spectrum_{slug}.csv"
        if out_path.is_file() and not force:
            logger.info("Skipping spectrum for %s (%s already exists)", slug, out_path)
            written[slug] = out_path
            continue

        if smoke:
            _, _, _, E, _ = _ensure_smoke_model_cache(
                cfg=cfg,
                cache_dir=cache_dir,
                model_slug=slug,
                d=int(spec["d"]),
                force=False,
            )
        else:
            E, _, _, _ = load_cached_embeddings(cache_dir, slug)

        logger.info("Computing SVD spectrum for %s (E=%s)...", slug, E.shape)
        sigma = svdrag_reduce.svd_spectrum(E)
        write_spectrum_csv(
            sigma=sigma,
            path=out_path,
            energy_ratio_fn=svdrag_reduce.energy_ratio,
        )
        written[slug] = out_path
        logger.info("Wrote %s (%d components)", out_path, len(sigma))

    elapsed = time.perf_counter() - t0
    update_run_info(
        results_dir=results_dir,
        cfg=cfg,
        stage_name="02_svd_spectrum",
        elapsed_sec=elapsed,
        smoke=smoke,
    )
    return written


def _load_or_compute_sigma(results_dir: Path, model_slug: str, E: np.ndarray) -> np.ndarray:
    """Reuse spectrum_{model}.csv if available, otherwise compute svd_spectrum(E)."""
    spec_path = results_dir / f"spectrum_{model_slug}.csv"
    if spec_path.is_file():
        df = pd.read_csv(spec_path)
        if "sigma" in df.columns and len(df) == min(E.shape):
            return df["sigma"].to_numpy(dtype=np.float64)
    from svdrag import reduce as svdrag_reduce

    return np.asarray(svdrag_reduce.svd_spectrum(E), dtype=np.float64)


def _evaluate_projected(
    model_slug: str,
    method: str,
    k: int,
    seed: int | None,
    n_docs: int,
    d: int,
    Z_docs: np.ndarray,
    Z_queries: np.ndarray,
    doc_ids: list[str],
    query_ids: list[str],
    qrels: dict[str, dict[str, int]],
    cfg: dict[str, Any],
    energy_ratio_val: float | None = None,
    recon_rel_err_val: float | None = None,
) -> dict[str, Any]:
    """Run retrieval, quality metrics, storage, and latency measurement for one config."""
    from svdrag import metrics as svdrag_metrics
    from svdrag import retrieve as svdrag_retrieve

    eval_cfg = cfg.get("eval", {})
    recall_ks = [int(x) for x in eval_cfg.get("recall_ks", [10, 100])]
    ndcg_k = int(eval_cfg.get("ndcg_k", 10))
    latency_k = int(eval_cfg.get("latency_k", 10))
    latency_repeats = int(eval_cfg.get("latency_repeats", 3))

    Z_docs_c = np.ascontiguousarray(Z_docs, dtype=np.float32)
    Z_queries_c = np.ascontiguousarray(Z_queries, dtype=np.float32)

    top_k_max = min(max([*recall_ks, ndcg_k]), n_docs)
    idx = svdrag_retrieve.topk(Z_docs_c, Z_queries_c, top_k_max)

    k10 = min(10, top_k_max)
    k100 = min(100, top_k_max)
    rec10 = float(svdrag_metrics.recall_at_k(idx[:, :k10], doc_ids, query_ids, qrels, 10))
    ndcg10 = float(svdrag_metrics.ndcg_at_k(idx[:, :k10], doc_ids, query_ids, qrels, 10))
    rec100 = float(svdrag_metrics.recall_at_k(idx[:, :k100], doc_ids, query_ids, qrels, 100))
    stor_mb = float(svdrag_metrics.storage_mb(n_docs, d, k, method))
    lat_ms = float(
        svdrag_metrics.time_search(
            Z_docs_c,
            Z_queries_c,
            min(latency_k, n_docs),
            repeats=latency_repeats,
        )
    )

    return {
        "model": model_slug,
        "method": method,
        "k": int(k),
        "seed": int(seed) if seed is not None else None,
        "recall@10": rec10,
        "ndcg@10": ndcg10,
        "recall@100": rec100,
        "storage_mb": stor_mb,
        "latency_ms": lat_ms,
        "energy_ratio": energy_ratio_val,
        "recon_rel_err": recon_rel_err_val,
    }


def _load_eval_data_for_model(
    cfg: dict[str, Any],
    cache_dir: Path,
    results_dir: Path,
    model_slug: str,
    d_expected: int,
    smoke: bool,
    fiqa_cache: dict[str, Any],
) -> tuple[list[str], list[str], dict[str, dict[str, int]], np.ndarray, np.ndarray]:
    """Load (doc_ids, query_ids, qrels, E, Q) for a model in normal or smoke mode."""
    if smoke:
        doc_ids, query_ids, qrels, E, Q = _ensure_smoke_model_cache(
            cfg=cfg,
            cache_dir=cache_dir,
            model_slug=model_slug,
            d=d_expected,
            force=False,
        )
        if not (results_dir / "dataset_stats.json").is_file():
            write_dataset_stats(
                results_dir=results_dir,
                doc_ids=doc_ids,
                query_ids=query_ids,
                qrels=qrels,
                doc_texts=None,
                query_texts=None,
                dataset_name="synthetic",
                split="test",
                smoke=True,
            )
        return doc_ids, query_ids, qrels, E, Q

    if "fiqa" not in fiqa_cache:
        from svdrag import data as svdrag_data

        fiqa_cache["fiqa"] = svdrag_data.load_fiqa(cache_dir)
        doc_ids_f, doc_texts_f, query_ids_f, query_texts_f, qrels_f = fiqa_cache["fiqa"]
        if not (results_dir / "dataset_stats.json").is_file():
            dataset_cfg = cfg.get("dataset", {})
            write_dataset_stats(
                results_dir=results_dir,
                doc_ids=doc_ids_f,
                query_ids=query_ids_f,
                qrels=qrels_f,
                doc_texts=doc_texts_f,
                query_texts=query_texts_f,
                dataset_name=str(dataset_cfg.get("name", "fiqa")),
                split=str(dataset_cfg.get("split", "test")),
                smoke=False,
            )

    doc_ids_f, _, query_ids_f, _, qrels = fiqa_cache["fiqa"]
    E, Q, cached_doc_ids, cached_query_ids = load_cached_embeddings(cache_dir, model_slug)
    doc_ids = cached_doc_ids if cached_doc_ids is not None else doc_ids_f
    query_ids = cached_query_ids if cached_query_ids is not None else query_ids_f

    if len(doc_ids) != E.shape[0]:
        raise ValueError(
            f"Mismatch between len(doc_ids)={len(doc_ids)} and E.shape[0]={E.shape[0]} for {model_slug}"
        )
    if len(query_ids) != Q.shape[0]:
        raise ValueError(
            f"Mismatch between len(query_ids)={len(query_ids)} and Q.shape[0]={Q.shape[0]} for {model_slug}"
        )
    return doc_ids, query_ids, qrels, E, Q


def _metrics_has_scope(
    results_dir: Path,
    models: list[str],
    methods: list[str],
) -> bool:
    """Return True if metrics.csv already contains all (model, method) pairs."""
    metrics_path = results_dir / "metrics.csv"
    summary_path = results_dir / "metrics_summary.csv"
    knee_path = results_dir / "knee_points.csv"
    if not (metrics_path.is_file() and summary_path.is_file() and knee_path.is_file()):
        return False
    df = read_metrics_csv(metrics_path)
    if df.empty:
        return False
    present = set(zip(df["model"].astype(str), df["method"].astype(str)))
    return all((m, meth) in present for m in models for meth in methods)


def run_eval_main_stage(
    cfg: dict[str, Any],
    smoke: bool = False,
    force: bool = False,
) -> pd.DataFrame:
    """Stage 3: evaluate main grid (both models x {full, svd, naive, random} x k)."""
    from svdrag import reduce as svdrag_reduce

    t0 = time.perf_counter()
    paths = resolve_paths(cfg, smoke=smoke)
    cache_dir = paths["cache_dir"]
    results_dir = paths["results_dir"]
    results_dir.mkdir(parents=True, exist_ok=True)

    model_specs = get_model_specs(cfg, smoke=smoke)
    main_methods = list(cfg.get("methods", {}).get("main", ["full", "svd", "naive", "random"]))
    model_names = list(model_specs.keys())

    if not force and _metrics_has_scope(results_dir, model_names, main_methods):
        logger.info("Skipping main evaluation (outputs already present in %s)", results_dir)
        return read_metrics_csv(results_dir / "metrics.csv")

    k_grid = [int(k) for k in cfg.get("k_grid", [768, 512, 384, 256, 128, 64, 32, 16])]
    random_seeds = [int(s) for s in cfg.get("random_seeds", [42, 43, 44, 45, 46])]
    knee_thresholds = [float(t) for t in cfg.get("eval", {}).get("knee_thresholds", [0.90, 0.95, 0.99])]

    rows: list[dict[str, Any]] = []
    fiqa_cache: dict[str, Any] = {}

    for slug, spec in model_specs.items():
        doc_ids, query_ids, qrels, E, Q = _load_eval_data_for_model(
            cfg=cfg,
            cache_dir=cache_dir,
            results_dir=results_dir,
            model_slug=slug,
            d_expected=int(spec["d"]),
            smoke=smoke,
            fiqa_cache=fiqa_cache,
        )
        n_docs, d = E.shape
        k_values = valid_k_grid(d, k_grid)
        sigma = _load_or_compute_sigma(results_dir, slug, E)

        logger.info("Evaluating main grid for %s (n=%d, d=%d, k=%s)", slug, n_docs, d, k_values)

        if "full" in main_methods:
            reducer = svdrag_reduce.make_reducer("full", None)
            reducer.fit(E)
            Z_docs = reducer.transform_docs(E, d)
            Z_queries = reducer.transform_queries(Q, d)
            row = _evaluate_projected(
                model_slug=slug,
                method="full",
                k=d,
                seed=None,
                n_docs=n_docs,
                d=d,
                Z_docs=Z_docs,
                Z_queries=Z_queries,
                doc_ids=doc_ids,
                query_ids=query_ids,
                qrels=qrels,
                cfg=cfg,
            )
            rows.append(row)
            logger.info(
                "  [%s] full k=%d | R@10=%.4f nDCG@10=%.4f R@100=%.4f | %.2f MB | %.3f ms",
                slug,
                d,
                row["recall@10"],
                row["ndcg@10"],
                row["recall@100"],
                row["storage_mb"],
                row["latency_ms"],
            )

        if "svd" in main_methods:
            # Fit SVD once per model, then slice for all k (Section 4.4)
            reducer = svdrag_reduce.make_reducer("svd", None)
            reducer.fit(E)
            for k in k_values:
                Z_docs = reducer.transform_docs(E, k)
                Z_queries = reducer.transform_queries(Q, k)
                e_ratio = float(svdrag_reduce.energy_ratio(sigma, k))
                r_err = float(svdrag_reduce.recon_rel_err(sigma, k))
                row = _evaluate_projected(
                    model_slug=slug,
                    method="svd",
                    k=k,
                    seed=None,
                    n_docs=n_docs,
                    d=d,
                    Z_docs=Z_docs,
                    Z_queries=Z_queries,
                    doc_ids=doc_ids,
                    query_ids=query_ids,
                    qrels=qrels,
                    cfg=cfg,
                    energy_ratio_val=e_ratio,
                    recon_rel_err_val=r_err,
                )
                rows.append(row)
                logger.info(
                    "  [%s] svd k=%d | R@10=%.4f nDCG@10=%.4f | energy=%.4f err=%.4f",
                    slug,
                    k,
                    row["recall@10"],
                    row["ndcg@10"],
                    e_ratio,
                    r_err,
                )

        if "naive" in main_methods:
            reducer = svdrag_reduce.make_reducer("naive", None)
            reducer.fit(E)
            for k in k_values:
                Z_docs = reducer.transform_docs(E, k)
                Z_queries = reducer.transform_queries(Q, k)
                row = _evaluate_projected(
                    model_slug=slug,
                    method="naive",
                    k=k,
                    seed=None,
                    n_docs=n_docs,
                    d=d,
                    Z_docs=Z_docs,
                    Z_queries=Z_queries,
                    doc_ids=doc_ids,
                    query_ids=query_ids,
                    qrels=qrels,
                    cfg=cfg,
                )
                rows.append(row)
                logger.info(
                    "  [%s] naive k=%d | R@10=%.4f nDCG@10=%.4f",
                    slug,
                    k,
                    row["recall@10"],
                    row["ndcg@10"],
                )

        if "random" in main_methods:
            for seed in random_seeds:
                for k in k_values:
                    reducer = svdrag_reduce.make_reducer("random", seed)
                    reducer.fit(E)
                    Z_docs = reducer.transform_docs(E, k)
                    Z_queries = reducer.transform_queries(Q, k)
                    row = _evaluate_projected(
                        model_slug=slug,
                        method="random",
                        k=k,
                        seed=seed,
                        n_docs=n_docs,
                        d=d,
                        Z_docs=Z_docs,
                        Z_queries=Z_queries,
                        doc_ids=doc_ids,
                        query_ids=query_ids,
                        qrels=qrels,
                        cfg=cfg,
                    )
                    rows.append(row)
            logger.info(
                "  [%s] random finished (%d seeds x %d k values)",
                slug,
                len(random_seeds),
                len(k_values),
            )

    combined = upsert_metrics(
        results_dir=results_dir,
        new_rows=rows,
        replace_methods=set(main_methods),
        replace_models=set(model_names),
    )
    summary = compute_metrics_summary(combined)
    write_summary_csv(summary, results_dir / "metrics_summary.csv")
    knees = compute_knee_points(summary, thresholds=knee_thresholds)
    write_knee_points_csv(knees, results_dir / "knee_points.csv")

    elapsed = time.perf_counter() - t0
    update_run_info(
        results_dir=results_dir,
        cfg=cfg,
        stage_name="03_eval_main",
        elapsed_sec=elapsed,
        smoke=smoke,
    )
    return combined


def run_eval_extra_stage(
    cfg: dict[str, Any],
    smoke: bool = False,
    force: bool = False,
) -> pd.DataFrame:
    """Stage 4: evaluate extra SVD variants (bge-base only) and update outputs."""
    from svdrag import reduce as svdrag_reduce

    t0 = time.perf_counter()
    paths = resolve_paths(cfg, smoke=smoke)
    cache_dir = paths["cache_dir"]
    results_dir = paths["results_dir"]
    results_dir.mkdir(parents=True, exist_ok=True)

    model_specs = get_model_specs(cfg, smoke=smoke)
    methods_cfg = cfg.get("methods", {})
    extra_methods = list(
        methods_cfg.get("extra", ["svd_centered", "svd_sample10", "svd_droptop"])
    )
    extra_models = [
        m for m in methods_cfg.get("extra_models", ["bge-base"]) if m in model_specs
    ]

    if not force and _metrics_has_scope(results_dir, extra_models, extra_methods):
        logger.info("Skipping extra evaluation (outputs already present in %s)", results_dir)
        return read_metrics_csv(results_dir / "metrics.csv")

    k_grid = [int(k) for k in cfg.get("k_grid", [768, 512, 384, 256, 128, 64, 32, 16])]
    base_seed = int(cfg.get("seed", 42))
    knee_thresholds = [float(t) for t in cfg.get("eval", {}).get("knee_thresholds", [0.90, 0.95, 0.99])]

    rows: list[dict[str, Any]] = []
    fiqa_cache: dict[str, Any] = {}

    for slug in extra_models:
        spec = model_specs[slug]
        doc_ids, query_ids, qrels, E, Q = _load_eval_data_for_model(
            cfg=cfg,
            cache_dir=cache_dir,
            results_dir=results_dir,
            model_slug=slug,
            d_expected=int(spec["d"]),
            smoke=smoke,
            fiqa_cache=fiqa_cache,
        )
        n_docs, d = E.shape
        k_values = valid_k_grid(d, k_grid)

        logger.info(
            "Evaluating extra SVD variants for %s (n=%d, d=%d, methods=%s)",
            slug,
            n_docs,
            d,
            extra_methods,
        )

        for method in extra_methods:
            # svd_sample10 is stochastic (10% random subsample); others are deterministic
            seed_arg = base_seed if method == "svd_sample10" else None
            reducer = svdrag_reduce.make_reducer(method, seed_arg)
            reducer.fit(E)

            for k in k_values:
                try:
                    Z_docs = reducer.transform_docs(E, k)
                    Z_queries = reducer.transform_queries(Q, k)
                except (ValueError, IndexError) as exc:
                    logger.warning(
                        "  [%s] %s skipped for k=%d (%s)",
                        slug,
                        method,
                        k,
                        exc,
                    )
                    continue

                row = _evaluate_projected(
                    model_slug=slug,
                    method=method,
                    k=k,
                    seed=seed_arg,
                    n_docs=n_docs,
                    d=d,
                    Z_docs=Z_docs,
                    Z_queries=Z_queries,
                    doc_ids=doc_ids,
                    query_ids=query_ids,
                    qrels=qrels,
                    cfg=cfg,
                )
                rows.append(row)
                logger.info(
                    "  [%s] %s k=%d | R@10=%.4f nDCG@10=%.4f",
                    slug,
                    method,
                    k,
                    row["recall@10"],
                    row["ndcg@10"],
                )

    combined = upsert_metrics(
        results_dir=results_dir,
        new_rows=rows,
        replace_methods=set(extra_methods),
        replace_models=set(extra_models),
    )
    summary = compute_metrics_summary(combined)
    write_summary_csv(summary, results_dir / "metrics_summary.csv")
    knees = compute_knee_points(summary, thresholds=knee_thresholds)
    write_knee_points_csv(knees, results_dir / "knee_points.csv")

    elapsed = time.perf_counter() - t0
    update_run_info(
        results_dir=results_dir,
        cfg=cfg,
        stage_name="04_eval_extra",
        elapsed_sec=elapsed,
        smoke=smoke,
    )
    return combined


def run_plots_stage(
    cfg: dict[str, Any],
    smoke: bool = False,
    force: bool = False,
) -> list[Path]:
    """Stage 5: generate all figures via svdrag.plots.make_all."""
    from svdrag import plots as svdrag_plots

    t0 = time.perf_counter()
    paths = resolve_paths(cfg, smoke=smoke)
    results_dir = paths["results_dir"]
    figures_dir = paths["figures_dir"]
    figures_dir.mkdir(parents=True, exist_ok=True)

    expected = [figures_dir / name for name in EXPECTED_FIGURES]
    if not force and all(p.is_file() for p in expected):
        logger.info("Skipping plots (all %d figures already exist in %s)", len(expected), figures_dir)
        return expected

    logger.info("Generating figures from %s -> %s...", results_dir, figures_dir)
    svdrag_plots.make_all(results_dir, figures_dir)

    elapsed = time.perf_counter() - t0
    update_run_info(
        results_dir=results_dir,
        cfg=cfg,
        stage_name="05_plots",
        elapsed_sec=elapsed,
        smoke=smoke,
    )
    return [p for p in expected if p.is_file()]
