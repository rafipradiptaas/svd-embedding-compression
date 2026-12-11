"""Dataset loading for BEIR FiQA-2018 and synthetic data generation."""

from __future__ import annotations

import csv
import json
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

import numpy as np

FIQA_BEIR_ZIP_URL = (
    "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/fiqa.zip"
)


def _format_doc_text(title: str | None, text: str | None) -> str:
    """Format document text as `title + ' ' + text` (trimmed of outer whitespace)."""
    t = (title or "").strip()
    b = (text or "").strip()
    if t and b:
        return f"{t} {b}"
    return t or b


def _filter_to_test_qrels(
    raw_docs: list[tuple[str, str]],
    raw_queries: list[tuple[str, str]],
    raw_qrels: dict[str, dict[str, int]],
) -> tuple[
    list[str],
    list[str],
    list[str],
    list[str],
    dict[str, dict[str, int]],
]:
    """Filter queries to those having positive test qrels referencing known docs."""
    doc_ids = [did for did, _ in raw_docs]
    doc_texts = [text for _, text in raw_docs]
    doc_id_set = set(doc_ids)

    filtered_qrels: dict[str, dict[str, int]] = {}
    for qid, rels in raw_qrels.items():
        valid = {
            did: int(score)
            for did, score in rels.items()
            if did in doc_id_set and int(score) > 0
        }
        if valid:
            filtered_qrels[qid] = valid

    query_ids: list[str] = []
    query_texts: list[str] = []
    qrels: dict[str, dict[str, int]] = {}
    for qid, qtext in raw_queries:
        if qid in filtered_qrels:
            query_ids.append(qid)
            query_texts.append(qtext)
            qrels[qid] = filtered_qrels[qid]

    return doc_ids, doc_texts, query_ids, query_texts, qrels


def load_beir_dir(
    beir_dir: str | Path,
) -> tuple[
    list[str],
    list[str],
    list[str],
    list[str],
    dict[str, dict[str, int]],
]:
    """Load a BEIR-formatted dataset directory (corpus.jsonl, queries.jsonl, qrels/test.tsv)."""
    base = Path(beir_dir)
    corpus_path = base / "corpus.jsonl"
    queries_path = base / "queries.jsonl"
    qrels_path = base / "qrels" / "test.tsv"

    for path in (corpus_path, queries_path, qrels_path):
        if not path.exists():
            raise FileNotFoundError(f"Expected BEIR file not found: {path}")

    raw_docs: list[tuple[str, str]] = []
    with corpus_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            did = str(row["_id"])
            text = _format_doc_text(row.get("title"), row.get("text"))
            raw_docs.append((did, text))

    raw_queries: list[tuple[str, str]] = []
    with queries_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            row = json.loads(line)
            qid = str(row["_id"])
            qtext = (row.get("text") or "").strip()
            raw_queries.append((qid, qtext))

    raw_qrels: dict[str, dict[str, int]] = {}
    with qrels_path.open("r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        for row in reader:
            qid = str(row["query-id"])
            did = str(row["corpus-id"])
            score = int(row["score"])
            raw_qrels.setdefault(qid, {})[did] = score

    return _filter_to_test_qrels(raw_docs, raw_queries, raw_qrels)


def _load_fiqa_from_hf(
    hf_cache_dir: Path,
) -> tuple[
    list[str],
    list[str],
    list[str],
    list[str],
    dict[str, dict[str, int]],
]:
    """Load FiQA test split via Hugging Face datasets (`BeIR/fiqa` + `BeIR/fiqa-qrels`)."""
    from datasets import load_dataset  # Lazy import so tests don't require datasets.

    cache_str = str(hf_cache_dir)
    corpus_ds = load_dataset("BeIR/fiqa", "corpus", split="corpus", cache_dir=cache_str)
    queries_ds = load_dataset(
        "BeIR/fiqa", "queries", split="queries", cache_dir=cache_str
    )
    qrels_ds = load_dataset("BeIR/fiqa-qrels", split="test", cache_dir=cache_str)

    raw_docs = [
        (str(row["_id"]), _format_doc_text(row.get("title"), row.get("text")))
        for row in corpus_ds
    ]
    raw_queries = [
        (str(row["_id"]), (row.get("text") or "").strip()) for row in queries_ds
    ]

    raw_qrels: dict[str, dict[str, int]] = {}
    for row in qrels_ds:
        qid = str(row["query-id"])
        did = str(row["corpus-id"])
        score = int(row["score"])
        raw_qrels.setdefault(qid, {})[did] = score

    return _filter_to_test_qrels(raw_docs, raw_queries, raw_qrels)


def _download_fiqa_beir_zip(cache_dir: Path) -> Path:
    """Download and extract the official BEIR FiQA archive into cache_dir/fiqa."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    zip_path = cache_dir / "fiqa.zip"
    target_dir = cache_dir / "fiqa"

    if not zip_path.exists():
        urllib.request.urlretrieve(FIQA_BEIR_ZIP_URL, zip_path)

    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(cache_dir)

    if not (target_dir / "corpus.jsonl").exists():
        raise RuntimeError(
            f"Downloaded FiQA archive did not extract expected files into {target_dir}"
        )
    return target_dir


def load_fiqa(
    cache_dir: str | Path = "cache",
) -> tuple[
    list[str],
    list[str],
    list[str],
    list[str],
    dict[str, dict[str, int]],
]:
    """Load FiQA-2018 (BEIR test split).

    Checks for a local BEIR directory at ``{cache_dir}/fiqa/`` first, then tries
    Hugging Face ``BeIR/fiqa`` + ``BeIR/fiqa-qrels``, and falls back to the official
    BEIR zip archive if HF dataset scripts are unavailable.

    Returns:
        Tuple ``(doc_ids, doc_texts, query_ids, query_texts, qrels)`` where
        ``qrels[qid][doc_id] = relevance_score`` and only queries with test qrels
        are included.
    """
    cache_path = Path(cache_dir)
    local_beir_dir = cache_path / "fiqa"
    if (local_beir_dir / "corpus.jsonl").exists() and (
        local_beir_dir / "qrels" / "test.tsv"
    ).exists():
        return load_beir_dir(local_beir_dir)

    hf_error: Exception | None = None
    try:
        return _load_fiqa_from_hf(cache_path / "hf_datasets")
    except Exception as exc:  # pragma: no cover - network/env fallback
        hf_error = exc

    try:
        extracted_dir = _download_fiqa_beir_zip(cache_path)
        return load_beir_dir(extracted_dir)
    except Exception as zip_exc:  # pragma: no cover - network/env fallback
        raise RuntimeError(
            f"Failed to load FiQA from Hugging Face ({hf_error}) "
            f"and BEIR zip fallback ({zip_exc})."
        ) from zip_exc


def make_synthetic(
    n_docs: int = 2000,
    d: int = 64,
    n_queries: int = 50,
    seed: int = 42,
    n_relevant: int = 3,
    effective_rank: int | None = None,
) -> tuple[
    list[str],
    list[str],
    list[str],
    list[str],
    dict[str, dict[str, int]],
    np.ndarray,
    np.ndarray,
]:
    """Generate a synthetic retrieval dataset with low-rank-plus-noise embeddings.

    Returns the same 5-tuple as :func:`load_fiqa` followed by L2-normalized
    ``float32`` document embeddings ``E`` and query embeddings ``Q``:
    ``(doc_ids, doc_texts, query_ids, query_texts, qrels, E, Q)``.
    """
    if n_docs <= 0 or d <= 0 or n_queries <= 0:
        raise ValueError("n_docs, d, and n_queries must be positive integers.")

    rng = np.random.default_rng(seed)
    rank = effective_rank if effective_rank is not None else max(4, min(d // 4, 16))
    rank = max(1, min(rank, d))
    n_rel = max(1, min(n_relevant, n_docs))

    # Random orthogonal basis so signal is not aligned with coordinate axes.
    q_mat, _ = np.linalg.qr(rng.standard_normal((d, d)))
    basis = q_mat[:, :rank]

    # Power-law decaying latent spectrum + small isotropic background noise.
    spectrum = 1.0 / (np.arange(1, rank + 1, dtype=np.float64) ** 0.75)
    latent_docs = rng.standard_normal((n_docs, rank)) * spectrum
    noise_docs = rng.standard_normal((n_docs, d)) * (0.08 / np.sqrt(d))
    E_raw = latent_docs @ basis.T + noise_docs
    E_norms = np.linalg.norm(E_raw, axis=1, keepdims=True)
    E = (E_raw / np.where(E_norms == 0.0, 1.0, E_norms)).astype(np.float32)

    doc_ids = [f"doc_{i}" for i in range(n_docs)]
    doc_texts = [
        f"Financial report {i} discussing equity valuation earnings risk and portfolio return"
        for i in range(n_docs)
    ]

    # Build queries around randomly chosen anchor documents and their true neighbors.
    replace = n_queries > n_docs
    anchors = rng.choice(n_docs, size=n_queries, replace=replace)
    query_ids = [f"q_{i}" for i in range(n_queries)]
    query_texts = [
        f"How does financial strategy {i} impact portfolio risk and earnings?"
        for i in range(n_queries)
    ]

    qrels: dict[str, dict[str, int]] = {}
    Q_list = np.empty((n_queries, d), dtype=np.float32)
    for qi, anchor in enumerate(anchors):
        sims = E @ E[anchor]
        if n_rel < n_docs:
            top_idx = np.argpartition(-sims, kth=n_rel - 1)[:n_rel]
            top_idx = top_idx[np.argsort(-sims[top_idx])]
        else:
            top_idx = np.argsort(-sims)

        qrels[query_ids[qi]] = {doc_ids[int(j)]: 1 for j in top_idx}

        mean_vec = E[top_idx].mean(axis=0).astype(np.float64)
        q_vec = mean_vec + rng.standard_normal(d) * (0.05 / np.sqrt(d))
        q_norm = np.linalg.norm(q_vec)
        Q_list[qi] = (q_vec / (q_norm if q_norm > 0 else 1.0)).astype(np.float32)

    return doc_ids, doc_texts, query_ids, query_texts, qrels, E, Q_list


def compute_dataset_stats(
    doc_ids: list[str],
    doc_texts: list[str],
    query_ids: list[str],
    query_texts: list[str],
    qrels: dict[str, dict[str, int]],
) -> dict[str, Any]:
    """Compute summary statistics matching results/dataset_stats.json."""
    rel_counts = [
        sum(1 for score in qrels.get(qid, {}).values() if score > 0)
        for qid in query_ids
    ]
    doc_word_lens = [len(t.split()) for t in doc_texts]
    query_word_lens = [len(t.split()) for t in query_texts]

    return {
        "n_docs": len(doc_ids),
        "n_queries": len(query_ids),
        "avg_relevant_per_query": float(np.mean(rel_counts)) if rel_counts else 0.0,
        "avg_doc_words": float(np.mean(doc_word_lens)) if doc_word_lens else 0.0,
        "avg_query_words": float(np.mean(query_word_lens)) if query_word_lens else 0.0,
    }
