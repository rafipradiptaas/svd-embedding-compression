"""Offline unit tests for svdrag.data and svdrag.embed (no network, no torch)."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from svdrag.data import compute_dataset_stats, load_fiqa, make_synthetic
from svdrag.embed import (
    BGE_QUERY_PREFIX,
    MODEL_DIMS,
    MODEL_NAMES,
    QUERY_PREFIXES,
    embed_texts,
    get_model_name,
    get_query_prefix,
    load_cached_ids,
    load_or_embed,
    resolve_device,
    save_embeddings,
)


def test_load_fiqa_from_local_beir_dir(tmp_path: Path) -> None:
    fiqa_dir = tmp_path / "fiqa"
    (fiqa_dir / "qrels").mkdir(parents=True)

    corpus_rows = [
        {"_id": "10", "title": "Dividends", "text": "Quarterly payout details."},
        {"_id": "20", "title": "", "text": "Bond yield curve basics."},
        {"_id": "30", "title": "Tax", "text": ""},
    ]
    (fiqa_dir / "corpus.jsonl").write_text(
        "\n".join(json.dumps(r) for r in corpus_rows) + "\n", encoding="utf-8"
    )

    query_rows = [
        {"_id": "q1", "text": "How do dividends work?"},
        {"_id": "q2", "text": "Query without test qrel should be excluded"},
        {"_id": "q3", "text": "What is a bond yield?"},
    ]
    (fiqa_dir / "queries.jsonl").write_text(
        "\n".join(json.dumps(r) for r in query_rows) + "\n", encoding="utf-8"
    )

    qrels_tsv = (
        "query-id\tcorpus-id\tscore\n"
        "q1\t10\t1\n"
        "q3\t20\t2\n"
        "q3\t30\t0\n"
    )
    (fiqa_dir / "qrels" / "test.tsv").write_text(qrels_tsv, encoding="utf-8")

    doc_ids, doc_texts, query_ids, query_texts, qrels = load_fiqa(tmp_path)

    assert doc_ids == ["10", "20", "30"]
    assert doc_texts == [
        "Dividends Quarterly payout details.",
        "Bond yield curve basics.",
        "Tax",
    ]
    assert query_ids == ["q1", "q3"]
    assert query_texts == ["How do dividends work?", "What is a bond yield?"]
    assert qrels == {"q1": {"10": 1}, "q3": {"20": 2}}

    stats = compute_dataset_stats(doc_ids, doc_texts, query_ids, query_texts, qrels)
    assert stats["n_docs"] == 3
    assert stats["n_queries"] == 2
    assert stats["avg_relevant_per_query"] == pytest.approx(1.0)


def test_make_synthetic_contract_and_reproducibility() -> None:
    out1 = make_synthetic(n_docs=100, d=32, n_queries=15, seed=42)
    out2 = make_synthetic(n_docs=100, d=32, n_queries=15, seed=42)

    doc_ids, doc_texts, query_ids, query_texts, qrels, E, Q = out1
    assert len(doc_ids) == len(doc_texts) == 100
    assert len(query_ids) == len(query_texts) == len(qrels) == 15
    assert E.shape == (100, 32) and E.dtype == np.float32
    assert Q.shape == (15, 32) and Q.dtype == np.float32
    np.testing.assert_allclose(np.linalg.norm(E, axis=1), 1.0, atol=1e-5)
    np.testing.assert_allclose(np.linalg.norm(Q, axis=1), 1.0, atol=1e-5)

    np.testing.assert_array_equal(E, out2[5])
    np.testing.assert_array_equal(Q, out2[6])
    assert qrels == out2[4]


def test_embed_constants_and_device_resolution(monkeypatch: pytest.MonkeyPatch) -> None:
    assert MODEL_NAMES["minilm"] == "sentence-transformers/all-MiniLM-L6-v2"
    assert MODEL_NAMES["bge-base"] == "BAAI/bge-base-en-v1.5"
    assert MODEL_DIMS == {"minilm": 384, "bge-base": 768}
    assert get_model_name("bge-base") == "BAAI/bge-base-en-v1.5"
    assert get_query_prefix("minilm") == ""
    assert get_query_prefix("bge-base") == BGE_QUERY_PREFIX
    assert QUERY_PREFIXES["bge-base"].startswith("Represent this sentence")

    # Explicit device bypasses torch lookup
    assert resolve_device("cpu") == "cpu"
    assert resolve_device("mps") == "mps"

    # Mock torch to test cuda > mps > cpu priority
    fake_torch = types.ModuleType("torch")
    fake_torch.cuda = types.SimpleNamespace(is_available=lambda: True)  # type: ignore[attr-defined]
    fake_torch.backends = types.SimpleNamespace(  # type: ignore[attr-defined]
        mps=types.SimpleNamespace(is_available=lambda: True)
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    assert resolve_device("auto") == "cuda"

    fake_torch.cuda = types.SimpleNamespace(is_available=lambda: False)  # type: ignore[attr-defined]
    assert resolve_device("auto") == "mps"

    fake_torch.backends = types.SimpleNamespace(  # type: ignore[attr-defined]
        mps=types.SimpleNamespace(is_available=lambda: False)
    )
    assert resolve_device("auto") == "cpu"


def test_embed_cache_load_offline_and_id_validation(tmp_path: Path) -> None:
    doc_ids, _, query_ids, _, _, E, Q = make_synthetic(
        n_docs=20, d=16, n_queries=5, seed=9
    )
    save_embeddings("minilm", tmp_path, E, Q, doc_ids, query_ids)

    cached_d, cached_q = load_cached_ids("minilm", tmp_path)
    assert cached_d == doc_ids
    assert cached_q == query_ids

    # Cache hit loads directly without torch or sentence-transformers
    E_loaded, Q_loaded = load_or_embed(
        "minilm", tmp_path, doc_ids=doc_ids, query_ids=query_ids
    )
    np.testing.assert_array_equal(E_loaded, E)
    np.testing.assert_array_equal(Q_loaded, Q)

    # Also works when doc_ids/query_ids are omitted
    E_loaded2, Q_loaded2 = load_or_embed("minilm", tmp_path)
    np.testing.assert_array_equal(E_loaded2, E)
    np.testing.assert_array_equal(Q_loaded2, Q)

    # Mismatched ID order raises ValueError
    with pytest.raises(ValueError, match="do not match"):
        load_or_embed("minilm", tmp_path, doc_ids=list(reversed(doc_ids)))


def test_embed_texts_applies_prefix_with_mocked_st(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, object] = {}

    class DummyST:
        def __init__(self, model_name: str, device: str = "cpu") -> None:
            captured["model_name"] = model_name
            captured["device"] = device

        def encode(
            self,
            texts: list[str],
            batch_size: int = 64,
            show_progress_bar: bool = True,
            convert_to_numpy: bool = True,
            normalize_embeddings: bool = True,
        ) -> np.ndarray:
            captured["texts"] = list(texts)
            captured["batch_size"] = batch_size
            # Intentionally return unnormalized vectors to test defensive L2 norm.
            return np.full((len(texts), 4), 2.0, dtype=np.float64)

    fake_st = types.ModuleType("sentence_transformers")
    fake_st.SentenceTransformer = DummyST  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_st)

    out = embed_texts(
        ["what is EBITDA?"],
        model_slug="bge-base",
        kind="query",
        device="cpu",
        batch_size=8,
    )
    assert captured["model_name"] == "BAAI/bge-base-en-v1.5"
    assert captured["device"] == "cpu"
    assert captured["texts"] == [f"{BGE_QUERY_PREFIX}what is EBITDA?"]
    assert out.dtype == np.float32
    assert out.shape == (1, 4)
    np.testing.assert_allclose(np.linalg.norm(out, axis=1), 1.0, atol=1e-6)


def test_load_fiqa_hf_path_with_mocked_datasets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fake_load_dataset(
        name: str, config: str | None = None, split: str | None = None, cache_dir: str | None = None
    ) -> list[dict[str, object]]:
        if name == "BeIR/fiqa" and config == "corpus":
            return [
                {"_id": "101", "title": "ETF", "text": "Index funds track markets."},
                {"_id": "102", "title": "", "text": "Options pricing model."},
            ]
        if name == "BeIR/fiqa" and config == "queries":
            return [
                {"_id": "1", "text": "What is an ETF?"},
                {"_id": "2", "text": "Unused train query"},
            ]
        if name == "BeIR/fiqa-qrels" and split == "test":
            # HF BeIR/fiqa-qrels often stores IDs as integers; verify str casting.
            return [{"query-id": 1, "corpus-id": 101, "score": 1}]
        raise AssertionError(f"Unexpected call: {name}, {config}, {split}")

    fake_ds = types.ModuleType("datasets")
    fake_ds.load_dataset = fake_load_dataset  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "datasets", fake_ds)

    doc_ids, doc_texts, query_ids, query_texts, qrels = load_fiqa(tmp_path)
    assert doc_ids == ["101", "102"]
    assert doc_texts == ["ETF Index funds track markets.", "Options pricing model."]
    assert query_ids == ["1"]
    assert query_texts == ["What is an ETF?"]
    assert qrels == {"1": {"101": 1}}


def test_load_or_embed_computes_saves_and_reloads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[list[str]] = []

    class DummyST:
        def __init__(self, model_name: str, device: str = "cpu") -> None:
            self.model_name = model_name
            self.device = device

        def encode(
            self,
            texts: list[str],
            batch_size: int = 64,
            show_progress_bar: bool = True,
            convert_to_numpy: bool = True,
            normalize_embeddings: bool = True,
        ) -> np.ndarray:
            calls.append(list(texts))
            rng = np.random.default_rng(len(texts))
            return rng.standard_normal((len(texts), 8)).astype(np.float32)

    fake_st = types.ModuleType("sentence_transformers")
    fake_st.SentenceTransformer = DummyST  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_st)

    doc_ids = ["d1", "d2", "d3"]
    doc_texts = ["doc one", "doc two", "doc three"]
    query_ids = ["q1", "q2"]
    query_texts = ["query one", "query two"]

    E1, Q1 = load_or_embed(
        "bge-base",
        tmp_path,
        doc_ids=doc_ids,
        doc_texts=doc_texts,
        query_ids=query_ids,
        query_texts=query_texts,
        device="cpu",
        batch_size=4,
    )
    assert len(calls) == 2
    assert calls[0] == doc_texts
    assert calls[1] == [f"{BGE_QUERY_PREFIX}{q}" for q in query_texts]
    assert E1.shape == (3, 8) and Q1.shape == (2, 8)

    # Second call hits cache (no additional encode calls)
    E2, Q2 = load_or_embed(
        "bge-base",
        tmp_path,
        doc_ids=doc_ids,
        doc_texts=doc_texts,
        query_ids=query_ids,
        query_texts=query_texts,
        device="cpu",
    )
    assert len(calls) == 2
    np.testing.assert_array_equal(E2, E1)
    np.testing.assert_array_equal(Q2, Q1)

