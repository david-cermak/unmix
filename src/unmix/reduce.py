from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from joblib import dump, load
from sklearn.decomposition import PCA, FastICA

from unmix.config import Config


def _n_pca_components(n_samples: int, n_features: int, requested: int) -> int:
    if n_samples <= 1:
        return min(1, n_features, requested)
    return max(1, min(requested, n_samples - 1, n_features))


def fit_pca(X: np.ndarray, cfg: Config) -> tuple[PCA, np.ndarray]:
    X = np.asarray(X, dtype=np.float64)
    n_comp = _n_pca_components(X.shape[0], X.shape[1], cfg.pca_components)
    pca = PCA(n_components=n_comp, random_state=cfg.random_state)
    X_pca = pca.fit_transform(X)
    return pca, X_pca


def fit_fastica(X_pca: np.ndarray, cfg: Config) -> tuple[FastICA, np.ndarray]:
    X_pca = np.asarray(X_pca, dtype=np.float64)
    n_comp = max(1, min(cfg.ica_components, X_pca.shape[1]))
    ica = FastICA(
        n_components=n_comp,
        random_state=cfg.random_state,
        max_iter=2000,
        tol=1e-4,
        whiten="unit-variance",
    )
    S = ica.fit_transform(X_pca)
    return ica, S


def save_pca_bundle(path: Path, pca: PCA, X_pca: np.ndarray, X: np.ndarray, chunk_ids: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    bundle: dict[str, Any] = {
        "pca": pca,
        "X_pca": X_pca.astype(np.float32),
        "X": X.astype(np.float32),
        "chunk_ids": chunk_ids,
    }
    dump(bundle, path)


def load_pca_bundle(path: Path) -> dict[str, Any]:
    return load(path)


def save_ica_bundle(path: Path, ica: FastICA, S: np.ndarray, chunk_ids: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    bundle: dict[str, Any] = {
        "ica": ica,
        "S": S.astype(np.float32),
        "chunk_ids": chunk_ids,
    }
    dump(bundle, path)


def load_ica_bundle(path: Path) -> dict[str, Any]:
    return load(path)
