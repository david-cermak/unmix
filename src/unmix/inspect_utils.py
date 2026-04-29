from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from rich.console import Console
from rich.table import Table
from sklearn.decomposition import PCA

from unmix.embed import l2_normalize_rows


def plot_chunk_length_hist(lengths: list[int], out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.hist(lengths, bins=min(40, max(10, len(lengths) // 5)))
    ax.set_xlabel("chunk length (chars)")
    ax.set_ylabel("count")
    ax.set_title("Chunk length distribution")
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)


def plot_cosine_sample_heatmap(X: np.ndarray, out: Path, max_n: int = 40) -> None:
    """Pairwise cosine similarity on the first max_n rows (sample)."""
    Xs = np.asarray(X[:max_n], dtype=np.float64)
    Xn = l2_normalize_rows(Xs)
    sim = Xn @ Xn.T
    out.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(sim, cmap="viridis", vmin=-1, vmax=1)
    ax.set_title(f"Cosine similarity (first {Xs.shape[0]} chunks)")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)


def plot_scree(pca: PCA, out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    ev = pca.explained_variance_ratio_
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.bar(range(1, len(ev) + 1), ev, color="steelblue")
    ax.set_xlabel("component")
    ax.set_ylabel("explained variance ratio")
    ax.set_title("PCA scree")
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)


def plot_cumulative_variance(pca: PCA, out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    ev = pca.explained_variance_ratio_
    cum = np.cumsum(ev)
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.plot(range(1, len(cum) + 1), cum, marker=".")
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("component")
    ax.set_ylabel("cumulative explained variance")
    ax.set_title("PCA cumulative variance")
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)


def plot_pca_scatter_2d(X_pca: np.ndarray, out: Path) -> None:
    if X_pca.shape[1] < 2:
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.scatter(X_pca[:, 0], X_pca[:, 1], s=8, alpha=0.6)
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.set_title("Chunks in PCA space")
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)


def plot_ica_activation_hist(S: np.ndarray, comp: int, out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    col = S[:, comp]
    fig, ax = plt.subplots(figsize=(5, 3))
    ax.hist(col, bins=30, color="coral", edgecolor="white")
    ax.set_title(f"ICA component {comp} activations")
    ax.set_xlabel("activation")
    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)


def print_embed_summary(X: np.ndarray, console: Console) -> None:
    X = np.asarray(X, dtype=np.float64)
    console.print(f"[bold]Embed[/bold]: X shape {X.shape}")
    norms = np.linalg.norm(X, axis=1)
    console.print(
        f"  Row L2 norms: min/median/max = {norms.min():.4f} / {np.median(norms):.4f} / {norms.max():.4f}"
    )
    if np.any(~np.isfinite(X)):
        console.print("[red]  Warning: non-finite values in X[/red]")
    # a few dim stats (first 8 dims)
    d = min(8, X.shape[1])
    table = Table("dim", "mean", "std", show_header=True)
    for j in range(d):
        table.add_row(str(j), f"{X[:, j].mean():.5f}", f"{X[:, j].std():.5f}")
    console.print(table)


def print_pca_summary(pca: PCA, console: Console) -> None:
    ev = pca.explained_variance_ratio_
    console.print(f"[bold]PCA[/bold]: {pca.n_components_} components, input dim {pca.n_features_in_}")
    console.print(f"  Total explained variance (fitted comps): {float(np.sum(ev)):.4f}")
    console.print(f"  Top 5 variance ratios: {', '.join(f'{v:.4f}' for v in ev[:5])}")


def print_ica_table(S: np.ndarray, console: Console) -> None:
    from scipy.stats import kurtosis as kt

    S = np.asarray(S, dtype=np.float64)
    table = Table("comp", "kurtosis (excess)", "min", "max", show_header=True)
    for j in range(S.shape[1]):
        col = S[:, j]
        k = float(kt(col, fisher=True, bias=False)) if col.size > 3 else float("nan")
        table.add_row(str(j), f"{k:.4f}", f"{col.min():.4f}", f"{col.max():.4f}")
    console.print(table)
