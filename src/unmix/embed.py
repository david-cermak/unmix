from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import httpx
import numpy as np
from rich.console import Console
from rich.progress import BarColumn, Progress, TaskProgressColumn, TextColumn

from unmix.config import Config


def _parse_embedding_vector(data: dict[str, Any]) -> list[float] | None:
    """Extract one float vector from Ollama JSON (supports current and legacy shapes)."""
    emb = data.get("embedding")
    if isinstance(emb, list) and len(emb) > 0:
        return [float(x) for x in emb]
    # POST /api/embed returns "embeddings": [[...], ...]
    embs = data.get("embeddings")
    if isinstance(embs, list) and len(embs) > 0:
        first = embs[0]
        if isinstance(first, list) and len(first) > 0:
            return [float(x) for x in first]
    return None


def _post_embedding(client: httpx.Client, base: str, model: str, text: str) -> list[float]:
    """Call Ollama: prefer POST /api/embed (current); fall back to legacy /api/embeddings.

    Legacy /api/embeddings expects ``prompt`` and returns ``embedding``. Sending only
    ``input`` to that endpoint can return HTTP 200 with an empty ``embedding`` list,
    which yields a (n, 0) matrix and breaks PCA.
    """
    base = base.rstrip("/")
    last_err: str | None = None

    embed_url = f"{base}/api/embed"
    r = client.post(embed_url, json={"model": model, "input": text}, timeout=120.0)
    if r.status_code == 200:
        vec = _parse_embedding_vector(r.json())
        if vec:
            return vec
        last_err = f"/api/embed 200 but no non-empty vector: {r.text[:300]!r}"
    elif r.status_code != 404:
        last_err = f"/api/embed {r.status_code}: {r.text[:500]}"
        if r.status_code >= 500:
            r.raise_for_status()

    legacy_url = f"{base}/api/embeddings"
    for key in ("prompt", "input"):
        r2 = client.post(legacy_url, json={"model": model, key: text}, timeout=120.0)
        if r2.status_code != 200:
            last_err = f"/api/embeddings ({key}) {r2.status_code}: {r2.text[:500]}"
            if r2.status_code >= 500:
                r2.raise_for_status()
            continue
        vec = _parse_embedding_vector(r2.json())
        if vec:
            return vec
        last_err = f"/api/embeddings ({key}) 200 but empty vector: {r2.text[:300]!r}"

    raise RuntimeError(f"Ollama embedding failed for model={model!r}. Last detail: {last_err}")


def l2_normalize_rows(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=np.float64)
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-12)
    return X / norms


def embed_chunks_ollama(
    chunks: list[dict[str, str]],
    cfg: Config,
    console: Console,
) -> tuple[np.ndarray, dict[str, Any]]:
    if not chunks:
        raise ValueError("no chunks to embed")
    base = cfg.ollama_host.rstrip("/")
    texts = [c["text"] for c in chunks]
    chunk_ids = [c["chunk_id"] for c in chunks]

    vectors: list[list[float]] = [[] for _ in chunks]

    def work(i: int, text: str) -> tuple[int, list[float]]:
        with httpx.Client() as client:
            vec = _post_embedding(client, base, cfg.embed_model, text)
        return i, vec

    n_workers = max(1, int(cfg.embed_concurrency))
    with Progress(
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("Embedding", total=len(chunks))
        if n_workers == 1:
            with httpx.Client() as client:
                for i, text in enumerate(texts):
                    vec = _post_embedding(client, base, cfg.embed_model, text)
                    vectors[i] = vec
                    progress.advance(task)
        else:
            with ThreadPoolExecutor(max_workers=n_workers) as ex:
                futures = {ex.submit(work, i, t): i for i, t in enumerate(texts)}
                for fut in as_completed(futures):
                    i, vec = fut.result()
                    vectors[i] = vec
                    progress.advance(task)

    dims = {len(v) for v in vectors}
    if not dims or dims == {0}:
        raise RuntimeError(
            "all embedding vectors are empty (0 dimensions). "
            "Use a current Ollama client: we call POST /api/embed first, then legacy /api/embeddings. "
            "If this persists, check `curl -s localhost:11434/api/version` and the model name."
        )
    if len(dims) != 1:
        raise RuntimeError(f"inconsistent embedding dimensions across chunks: {dims}")

    X = np.asarray(vectors, dtype=np.float64)
    X = l2_normalize_rows(X)
    meta: dict[str, Any] = {
        "ollama_host": cfg.ollama_host,
        "embed_model": cfg.embed_model,
        "embed_dim": int(X.shape[1]),
        "n_chunks": int(X.shape[0]),
        "chunk_ids": chunk_ids,
    }
    return X, meta


def save_embeddings(path: Path, X: np.ndarray, chunk_ids: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ids = np.array(chunk_ids, dtype=object)
    np.savez_compressed(path, X=X.astype(np.float32), chunk_ids=ids)


def load_embeddings(path: Path) -> tuple[np.ndarray, list[str]]:
    data = np.load(path, allow_pickle=True)
    X = np.asarray(data["X"], dtype=np.float64)
    raw_ids = data["chunk_ids"]
    ids = [str(x) for x in raw_ids.tolist()]
    return X, ids


def save_embed_meta(path: Path, meta: dict[str, Any]) -> None:
    # chunk_ids also in npz; keep json small
    slim = {k: v for k, v in meta.items() if k != "chunk_ids"}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(slim, indent=2), encoding="utf-8")


def load_embed_meta(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def ping_ollama(host: str, timeout: float = 5.0) -> None:
    base = host.rstrip("/")
    with httpx.Client() as client:
        r = client.get(f"{base}/api/tags", timeout=timeout)
        r.raise_for_status()
