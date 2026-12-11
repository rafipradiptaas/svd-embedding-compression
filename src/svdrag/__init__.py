"""svdrag: Truncated SVD embedding compression experiments for RAG."""

from svdrag.data import compute_dataset_stats, load_beir_dir, load_fiqa, make_synthetic
from svdrag.embed import (
    BGE_QUERY_PREFIX,
    DOC_PREFIXES,
    MODEL_DIMS,
    MODEL_NAMES,
    QUERY_PREFIXES,
    embed_texts,
    get_doc_prefix,
    get_model_name,
    get_query_prefix,
    load_cached_ids,
    load_or_embed,
    resolve_device,
    save_embeddings,
)
from svdrag.metrics import ndcg_at_k, recall_at_k, storage_mb, time_search
from svdrag.reduce import (
    REDUCTION_METHODS,
    Reducer,
    energy_ratio,
    l2_normalize,
    make_reducer,
    recon_frob_err,
    recon_rel_err,
    svd_spectrum,
)
from svdrag.retrieve import cosine_similarity, topk

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "BGE_QUERY_PREFIX",
    "DOC_PREFIXES",
    "MODEL_DIMS",
    "MODEL_NAMES",
    "QUERY_PREFIXES",
    "REDUCTION_METHODS",
    "Reducer",
    "compute_dataset_stats",
    "cosine_similarity",
    "embed_texts",
    "energy_ratio",
    "get_doc_prefix",
    "get_model_name",
    "get_query_prefix",
    "l2_normalize",
    "load_beir_dir",
    "load_cached_ids",
    "load_fiqa",
    "load_or_embed",
    "make_reducer",
    "make_synthetic",
    "ndcg_at_k",
    "recall_at_k",
    "recon_frob_err",
    "recon_rel_err",
    "resolve_device",
    "save_embeddings",
    "storage_mb",
    "svd_spectrum",
    "time_search",
    "topk",
]
