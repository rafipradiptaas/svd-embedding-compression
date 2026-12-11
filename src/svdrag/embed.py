"""Sentence-transformer embedding generation with disk caching."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal, Sequence

import numpy as np

BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

MODEL_NAMES: dict[str, str] = {
    "minilm": "sentence-transformers/all-MiniLM-L6-v2",
    "bge-base": "BAAI/bge-base-en-v1.5",
}

MODEL_DIMS: dict[str, int] = {
    "minilm": 384,
    "bge-base": 768,
}

QUERY_PREFIXES: dict[str, str] = {
    "minilm": "",
    "bge-base": BGE_QUERY_PREFIX,
}

DOC_PREFIXES: dict[str, str] = {
    "minilm": "",
    "bge-base": "",
}


def get_model_name(model_slug: str) -> str:
    """Resolve a configured model slug to its Hugging Face model ID."""
    if model_slug not in MODEL_NAMES:
        raise ValueError(
            f"Unknown model slug {model_slug!r}. Expected one of {sorted(MODEL_NAMES)}."
        )
    return MODEL_NAMES[model_slug]


def get_query_prefix(model_slug: str) -> str:
    """Return the official retrieval query prefix for a model slug."""
    if model_slug not in QUERY_PREFIXES:
        raise ValueError(
            f"Unknown model slug {model_slug!r}. Expected one of {sorted(QUERY_PREFIXES)}."
        )
    return QUERY_PREFIXES[model_slug]


def get_doc_prefix(model_slug: str) -> str:
    """Return the document/passage prefix for a model slug."""
    if model_slug not in DOC_PREFIXES:
        raise ValueError(
            f"Unknown model slug {model_slug!r}. Expected one of {sorted(DOC_PREFIXES)}."
        )
    return DOC_PREFIXES[model_slug]


def resolve_device(device: str = "auto") -> str:
    """Resolve execution device with priority ``cuda > mps > cpu`` when ``auto``."""
    if device != "auto":
        return device

    try:
        import torch  # Lazy import so offline/CPU tests do not require torch.
    except ImportError:
        return "cpu"

    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _l2_normalize_f32(X: np.ndarray) -> np.ndarray:
    arr = np.asarray(X, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    return (arr / norms).astype(np.float32, copy=False)


def _apply_prefix(
    texts: Sequence[str],
    model_slug: str,
    kind: Literal["doc", "query"],
) -> list[str]:
    if kind == "query":
        prefix = get_query_prefix(model_slug)
    elif kind == "doc":
        prefix = get_doc_prefix(model_slug)
    else:
        raise ValueError(f"kind must be 'doc' or 'query', got {kind!r}.")

    if not prefix:
        return list(texts)
    return [f"{prefix}{t}" for t in texts]


def _encode_with_model(
    model: object,
    texts: Sequence[str],
    model_slug: str,
    kind: Literal["doc", "query"],
    batch_size: int,
    show_progress_bar: bool,
) -> np.ndarray:
    if len(texts) == 0:
        return np.empty((0, MODEL_DIMS[model_slug]), dtype=np.float32)

    prefixed = _apply_prefix(texts, model_slug, kind)
    embeddings = model.encode(  # type: ignore[attr-defined]
        prefixed,
        batch_size=batch_size,
        show_progress_bar=show_progress_bar,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    return _l2_normalize_f32(embeddings)


def embed_texts(
    texts: Sequence[str],
    model_slug: str,
    kind: Literal["doc", "query"] = "doc",
    device: str = "auto",
    batch_size: int = 64,
    show_progress_bar: bool = True,
) -> np.ndarray:
    """Embed texts using SentenceTransformers, returning L2-normalized float32 arrays."""
    model_name = get_model_name(model_slug)
    if kind not in ("doc", "query"):
        raise ValueError(f"kind must be 'doc' or 'query', got {kind!r}.")
    if len(texts) == 0:
        return np.empty((0, MODEL_DIMS[model_slug]), dtype=np.float32)

    resolved = resolve_device(device)
    from sentence_transformers import SentenceTransformer  # Lazy import.

    model = SentenceTransformer(model_name, device=resolved)
    return _encode_with_model(
        model=model,
        texts=texts,
        model_slug=model_slug,
        kind=kind,
        batch_size=batch_size,
        show_progress_bar=show_progress_bar,
    )


def embeddings_dir(model_slug: str, cache_dir: str | Path) -> Path:
    """Return the cache directory path for a model's embeddings."""
    return Path(cache_dir) / "embeddings" / model_slug


def save_embeddings(
    model_slug: str,
    cache_dir: str | Path,
    E: np.ndarray,
    Q: np.ndarray,
    doc_ids: Sequence[str],
    query_ids: Sequence[str],
) -> Path:
    """Persist corpus/query embeddings and their ID ordering to disk."""
    out_dir = embeddings_dir(model_slug, cache_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    E_arr = np.asarray(E, dtype=np.float32)
    Q_arr = np.asarray(Q, dtype=np.float32)
    if E_arr.shape[0] != len(doc_ids):
        raise ValueError(
            f"Row count of E ({E_arr.shape[0]}) does not match len(doc_ids) ({len(doc_ids)})."
        )
    if Q_arr.shape[0] != len(query_ids):
        raise ValueError(
            f"Row count of Q ({Q_arr.shape[0]}) does not match len(query_ids) ({len(query_ids)})."
        )

    np.save(out_dir / "corpus.npy", E_arr)
    np.save(out_dir / "queries.npy", Q_arr)
    (out_dir / "doc_ids.json").write_text(
        json.dumps(list(doc_ids)), encoding="utf-8"
    )
    (out_dir / "query_ids.json").write_text(
        json.dumps(list(query_ids)), encoding="utf-8"
    )
    return out_dir


def load_cached_ids(
    model_slug: str,
    cache_dir: str | Path,
) -> tuple[list[str], list[str]]:
    """Load cached ``(doc_ids, query_ids)`` for a model slug."""
    out_dir = embeddings_dir(model_slug, cache_dir)
    doc_ids = json.loads((out_dir / "doc_ids.json").read_text(encoding="utf-8"))
    query_ids = json.loads((out_dir / "query_ids.json").read_text(encoding="utf-8"))
    return doc_ids, query_ids


def load_or_embed(
    model_slug: str,
    cache_dir: str | Path,
    doc_ids: Sequence[str] | None = None,
    doc_texts: Sequence[str] | None = None,
    query_ids: Sequence[str] | None = None,
    query_texts: Sequence[str] | None = None,
    device: str = "auto",
    batch_size: int = 64,
    force: bool = False,
    show_progress_bar: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Load cached embeddings or compute and save them under ``cache/embeddings/{slug}/``.

    When cached files exist and ``force`` is False, embeddings are loaded directly
    without importing ``torch`` or ``sentence_transformers``. If ``doc_ids`` or
    ``query_ids`` are provided, their order is verified against the cached ID files.
    """
    out_dir = embeddings_dir(model_slug, cache_dir)
    corpus_file = out_dir / "corpus.npy"
    queries_file = out_dir / "queries.npy"
    doc_ids_file = out_dir / "doc_ids.json"
    query_ids_file = out_dir / "query_ids.json"

    cache_ready = (
        corpus_file.exists()
        and queries_file.exists()
        and doc_ids_file.exists()
        and query_ids_file.exists()
    )

    if cache_ready and not force:
        cached_doc_ids, cached_query_ids = load_cached_ids(model_slug, cache_dir)
        if doc_ids is not None and list(doc_ids) != cached_doc_ids:
            raise ValueError(
                f"Cached doc_ids in {out_dir} do not match provided doc_ids. "
                "Pass force=True to recompute."
            )
        if query_ids is not None and list(query_ids) != cached_query_ids:
            raise ValueError(
                f"Cached query_ids in {out_dir} do not match provided query_ids. "
                "Pass force=True to recompute."
            )
        E = np.load(corpus_file).astype(np.float32, copy=False)
        Q = np.load(queries_file).astype(np.float32, copy=False)
        if E.shape[0] != len(cached_doc_ids) or Q.shape[0] != len(cached_query_ids):
            raise ValueError(
                f"Cached embedding shapes in {out_dir} do not match cached ID counts."
            )
        return E, Q

    if (
        doc_ids is None
        or doc_texts is None
        or query_ids is None
        or query_texts is None
    ):
        raise ValueError(
            f"Cached embeddings not found in {out_dir}; "
            "doc_ids, doc_texts, query_ids, and query_texts must be provided to compute them."
        )
    if len(doc_ids) != len(doc_texts):
        raise ValueError("doc_ids and doc_texts must have the same length.")
    if len(query_ids) != len(query_texts):
        raise ValueError("query_ids and query_texts must have the same length.")

    model_name = get_model_name(model_slug)
    resolved = resolve_device(device)
    from sentence_transformers import SentenceTransformer  # Lazy import.

    model = SentenceTransformer(model_name, device=resolved)
    E = _encode_with_model(
        model=model,
        texts=doc_texts,
        model_slug=model_slug,
        kind="doc",
        batch_size=batch_size,
        show_progress_bar=show_progress_bar,
    )
    Q = _encode_with_model(
        model=model,
        texts=query_texts,
        model_slug=model_slug,
        kind="query",
        batch_size=batch_size,
        show_progress_bar=show_progress_bar,
    )
    save_embeddings(model_slug, cache_dir, E, Q, doc_ids, query_ids)
    return E, Q
