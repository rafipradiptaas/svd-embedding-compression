"""NumPy-only dimensionality reduction methods for dense embeddings."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

REDUCTION_METHODS = (
    "full",
    "svd",
    "naive",
    "random",
    "svd_centered",
    "svd_sample10",
    "svd_droptop",
)


def _as_float_array(X: np.ndarray) -> np.ndarray:
    arr = np.asarray(X)
    if not np.issubdtype(arr.dtype, np.floating):
        arr = arr.astype(np.float64)
    return arr


def l2_normalize(X: np.ndarray) -> np.ndarray:
    """L2-normalize rows of a 2D array (or a single 1D vector), leaving zero vectors unchanged."""
    arr = _as_float_array(X)
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    safe_norms = np.where(norms == 0.0, 1.0, norms)
    return (arr / safe_norms).astype(arr.dtype, copy=False)


def svd_spectrum(E: np.ndarray) -> np.ndarray:
    """Return singular values of ``E`` in descending order without forming U or V."""
    arr = _as_float_array(E)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D matrix E, got shape {arr.shape}.")
    return np.linalg.svd(arr, full_matrices=False, compute_uv=False)


def energy_ratio(sigma: np.ndarray, k: int) -> float:
    """Compute cumulative singular value energy ratio: sum_{i<=k} sigma_i^2 / sum sigma_i^2."""
    if k < 0:
        raise ValueError(f"k must be non-negative, got {k}.")
    s = np.asarray(sigma, dtype=np.float64).ravel()
    total = float(np.sum(s * s))
    if total == 0.0:
        return 0.0 if k == 0 else 1.0
    k_eff = min(k, s.size)
    return float(np.sum(s[:k_eff] * s[:k_eff]) / total)


def recon_frob_err(sigma: np.ndarray, k: int) -> float:
    """Compute Frobenius reconstruction error ||E - E_k||_F from singular values."""
    if k < 0:
        raise ValueError(f"k must be non-negative, got {k}.")
    s = np.asarray(sigma, dtype=np.float64).ravel()
    k_eff = min(k, s.size)
    tail_sq = float(np.sum(s[k_eff:] * s[k_eff:]))
    return float(np.sqrt(max(tail_sq, 0.0)))


def recon_rel_err(sigma: np.ndarray, k: int) -> float:
    """Compute relative Frobenius reconstruction error ||E - E_k||_F / ||E||_F from sigma."""
    if k < 0:
        raise ValueError(f"k must be non-negative, got {k}.")
    s = np.asarray(sigma, dtype=np.float64).ravel()
    total = float(np.sum(s * s))
    if total == 0.0:
        return 0.0
    k_eff = min(k, s.size)
    tail_sq = float(np.sum(s[k_eff:] * s[k_eff:]))
    return float(np.sqrt(max(tail_sq, 0.0) / total))


class Reducer(ABC):
    """Base interface for embedding dimensionality reduction."""

    method: str = "base"

    def __init__(self, seed: int | None = None, normalize: bool = True) -> None:
        self.seed = seed
        self.normalize = normalize
        self.d_: int | None = None
        self.sigma_: np.ndarray | None = None

    @abstractmethod
    def fit(self, E: np.ndarray) -> "Reducer":
        """Fit reducer parameters on corpus embedding matrix ``E`` of shape ``(n, d)``."""

    @abstractmethod
    def _project(self, X: np.ndarray, k: int | None) -> np.ndarray:
        """Project a 2D array ``X`` of shape ``(m, d)`` to target dimension ``k``."""

    def _apply_transform(
        self,
        X: np.ndarray,
        k: int | None,
        normalize: bool | None = None,
    ) -> np.ndarray:
        arr = _as_float_array(X)
        is_1d = arr.ndim == 1
        if is_1d:
            arr_2d = arr[np.newaxis, :]
        elif arr.ndim == 2:
            arr_2d = arr
        else:
            raise ValueError(f"Expected 1D or 2D array, got shape {arr.shape}.")

        if self.d_ is not None and arr_2d.shape[1] != self.d_:
            raise ValueError(
                f"Input feature dim {arr_2d.shape[1]} does not match fitted dim {self.d_}."
            )

        projected = self._project(arr_2d, k)
        do_norm = self.normalize if normalize is None else normalize
        if do_norm:
            projected = l2_normalize(projected)
        return projected[0] if is_1d else projected

    def transform_docs(
        self,
        E: np.ndarray,
        k: int | None = None,
        normalize: bool | None = None,
    ) -> np.ndarray:
        """Transform corpus embeddings ``E`` to reduced dimension ``k``."""
        return self._apply_transform(E, k=k, normalize=normalize)

    def transform_queries(
        self,
        Q: np.ndarray,
        k: int | None = None,
        normalize: bool | None = None,
    ) -> np.ndarray:
        """Transform query embeddings ``Q`` to reduced dimension ``k``."""
        return self._apply_transform(Q, k=k, normalize=normalize)


class FullReducer(Reducer):
    """Identity baseline (keeps full d-dimensional embeddings)."""

    method = "full"

    def fit(self, E: np.ndarray) -> "FullReducer":
        arr = _as_float_array(E)
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D matrix E, got shape {arr.shape}.")
        self.d_ = arr.shape[1]
        return self

    def _project(self, X: np.ndarray, k: int | None) -> np.ndarray:
        if k is not None and k != X.shape[1]:
            raise ValueError(
                f"FullReducer expects k=None or k={X.shape[1]}, got k={k}."
            )
        return X.copy()


class NaiveReducer(Reducer):
    """Naive coordinate truncation: keeps the first ``k`` dimensions."""

    method = "naive"

    def fit(self, E: np.ndarray) -> "NaiveReducer":
        arr = _as_float_array(E)
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D matrix E, got shape {arr.shape}.")
        self.d_ = arr.shape[1]
        return self

    def _project(self, X: np.ndarray, k: int | None) -> np.ndarray:
        if k is None or k <= 0 or k > X.shape[1]:
            raise ValueError(
                f"k must satisfy 1 <= k <= {X.shape[1]}, got {k}."
            )
        return X[:, :k].copy()


class RandomReducer(Reducer):
    """Gaussian random projection: R in R^{d x k} with i.i.d. N(0, 1/k) entries."""

    method = "random"

    def __init__(self, seed: int | None = None, normalize: bool = True) -> None:
        super().__init__(seed=42 if seed is None else seed, normalize=normalize)
        self._matrices: dict[int, np.ndarray] = {}

    def fit(self, E: np.ndarray) -> "RandomReducer":
        arr = _as_float_array(E)
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D matrix E, got shape {arr.shape}.")
        self.d_ = arr.shape[1]
        self._matrices.clear()
        return self

    def _get_matrix(self, d: int, k: int, dtype: np.dtype) -> np.ndarray:
        if k not in self._matrices:
            rng = np.random.default_rng(self.seed)
            scale = 1.0 / np.sqrt(float(k))
            self._matrices[k] = rng.normal(loc=0.0, scale=scale, size=(d, k))
        return self._matrices[k].astype(dtype, copy=False)

    def _project(self, X: np.ndarray, k: int | None) -> np.ndarray:
        if self.d_ is None:
            raise RuntimeError("RandomReducer must be fitted before transform.")
        if k is None or k <= 0 or k > self.d_:
            raise ValueError(f"k must satisfy 1 <= k <= {self.d_}, got {k}.")
        R = self._get_matrix(self.d_, k, X.dtype)
        return (X @ R).astype(X.dtype, copy=False)


class SVDReducer(Reducer):
    """Truncated SVD projection: fit once with full_matrices=False, slice V_k per k."""

    method = "svd"

    def __init__(self, seed: int | None = None, normalize: bool = True) -> None:
        super().__init__(seed=seed, normalize=normalize)
        self.Vt_: np.ndarray | None = None

    def _fit_matrix(self, M: np.ndarray) -> None:
        _, S, Vt = np.linalg.svd(M, full_matrices=False)
        self.sigma_ = S
        self.Vt_ = Vt

    def fit(self, E: np.ndarray) -> "SVDReducer":
        arr = _as_float_array(E)
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D matrix E, got shape {arr.shape}.")
        self.d_ = arr.shape[1]
        self._fit_matrix(arr)
        return self

    def _project(self, X: np.ndarray, k: int | None) -> np.ndarray:
        if self.Vt_ is None:
            raise RuntimeError(f"{self.__class__.__name__} must be fitted before transform.")
        max_k = self.Vt_.shape[0]
        if k is None or k <= 0 or k > max_k:
            raise ValueError(f"k must satisfy 1 <= k <= {max_k}, got {k}.")
        Vk = self.Vt_[:k].T.astype(X.dtype, copy=False)
        return (X @ Vk).astype(X.dtype, copy=False)


class SVDCenteredReducer(SVDReducer):
    """Mean-centered SVD (PCA): subtracts corpus column mean before fit and projection."""

    method = "svd_centered"

    def __init__(self, seed: int | None = None, normalize: bool = True) -> None:
        super().__init__(seed=seed, normalize=normalize)
        self.mean_: np.ndarray | None = None

    def fit(self, E: np.ndarray) -> "SVDCenteredReducer":
        arr = _as_float_array(E)
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D matrix E, got shape {arr.shape}.")
        self.d_ = arr.shape[1]
        self.mean_ = arr.mean(axis=0, dtype=np.float64).astype(arr.dtype)
        self._fit_matrix(arr - self.mean_)
        return self

    def _project(self, X: np.ndarray, k: int | None) -> np.ndarray:
        if self.mean_ is None or self.Vt_ is None:
            raise RuntimeError("SVDCenteredReducer must be fitted before transform.")
        centered = X - self.mean_.astype(X.dtype, copy=False)
        return super()._project(centered, k)


class SVDSample10Reducer(SVDReducer):
    """SVD fit on a 10% random subsample of corpus documents, applied to all vectors."""

    method = "svd_sample10"

    def __init__(
        self,
        seed: int | None = None,
        normalize: bool = True,
        sample_frac: float = 0.10,
    ) -> None:
        super().__init__(seed=42 if seed is None else seed, normalize=normalize)
        self.sample_frac = sample_frac

    def fit(self, E: np.ndarray) -> "SVDSample10Reducer":
        arr = _as_float_array(E)
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D matrix E, got shape {arr.shape}.")
        n, d = arr.shape
        self.d_ = d
        n_sample = max(1, int(round(self.sample_frac * n)))
        n_sample = min(n_sample, n)
        rng = np.random.default_rng(self.seed)
        sample_idx = rng.choice(n, size=n_sample, replace=False)
        self._fit_matrix(arr[sample_idx])
        return self


class SVDDropTopReducer(SVDReducer):
    """Truncated SVD dropping the first singular component (uses components 2..k+1)."""

    method = "svd_droptop"

    def _project(self, X: np.ndarray, k: int | None) -> np.ndarray:
        if self.Vt_ is None:
            raise RuntimeError("SVDDropTopReducer must be fitted before transform.")
        max_k = self.Vt_.shape[0]
        if max_k < 2:
            raise ValueError(
                "SVDDropTopReducer requires at least 2 singular components."
            )
        if k is None or k <= 0 or k > max_k:
            raise ValueError(f"k must satisfy 1 <= k <= {max_k}, got {k}.")
        # Uses 1-indexed components 2..k+1 (0-indexed 1:k+1); when k == d, returns d-1 dims.
        Vk = self.Vt_[1 : k + 1].T.astype(X.dtype, copy=False)
        return (X @ Vk).astype(X.dtype, copy=False)


def make_reducer(
    method: str,
    seed: int | None = None,
    normalize: bool = True,
) -> Reducer:
    """Factory for dimensionality reduction strategies."""
    if method == "full":
        return FullReducer(seed=seed, normalize=normalize)
    if method == "svd":
        return SVDReducer(seed=seed, normalize=normalize)
    if method == "naive":
        return NaiveReducer(seed=seed, normalize=normalize)
    if method == "random":
        return RandomReducer(seed=seed, normalize=normalize)
    if method == "svd_centered":
        return SVDCenteredReducer(seed=seed, normalize=normalize)
    if method == "svd_sample10":
        return SVDSample10Reducer(seed=seed, normalize=normalize)
    if method == "svd_droptop":
        return SVDDropTopReducer(seed=seed, normalize=normalize)
    raise ValueError(
        f"Unknown reduction method {method!r}. Expected one of {REDUCTION_METHODS}."
    )
