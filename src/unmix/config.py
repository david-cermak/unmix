from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass
class Config:
    """Defaults aligned with SPEC.md; override via CLI where exposed."""

    ollama_host: str = "http://127.0.0.1:11434"
    embed_model: str = "qwen3-embedding:4b"
    pca_components: int = 50
    ica_components: int = 30
    min_chunk_len: int = 20
    top_k: int = 5
    embed_concurrency: int = 2
    random_state: int = 0


def artifact_paths(data_dir: Path) -> dict[str, Path]:
    data_dir = Path(data_dir)
    return {
        "ingest": data_dir / "01_ingest.jsonl",
        "chunks": data_dir / "02_chunks.jsonl",
        "embed": data_dir / "03_embeddings.npz",
        "embed_meta": data_dir / "03_embed_meta.json",
        "pca": data_dir / "04_pca.joblib",
        "ica": data_dir / "05_ica.joblib",
        "interpret": data_dir / "06_interpret.json",
    }
