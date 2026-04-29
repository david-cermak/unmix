from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import kurtosis, skew


def interpret_components(
    S: np.ndarray,
    chunks: list[dict[str, str]],
    top_k: int,
) -> dict[str, Any]:
    """Summaries and top/bottom activating chunks per ICA column."""
    S = np.asarray(S, dtype=np.float64)
    n, n_comp = S.shape
    if len(chunks) != n:
        raise ValueError(f"chunks ({len(chunks)}) and S rows ({n}) mismatch")

    components: list[dict[str, Any]] = []
    for j in range(n_comp):
        col = S[:, j]
        order = np.argsort(col)
        bottom_idx = order[:top_k].tolist()
        top_idx = order[-top_k:][::-1].tolist()
        components.append(
            {
                "index": j,
                "skewness": float(skew(col, bias=False)) if n > 2 else float("nan"),
                "kurtosis_excess": float(kurtosis(col, fisher=True, bias=False)) if n > 3 else float("nan"),
                "top": [
                    {
                        "activation": float(col[i]),
                        "chunk_id": chunks[i]["chunk_id"],
                        "source_path": chunks[i]["source_path"],
                        "text": chunks[i]["text"][:400],
                    }
                    for i in top_idx
                ],
                "bottom": [
                    {
                        "activation": float(col[i]),
                        "chunk_id": chunks[i]["chunk_id"],
                        "source_path": chunks[i]["source_path"],
                        "text": chunks[i]["text"][:400],
                    }
                    for i in bottom_idx
                ],
            }
        )
    return {"n_chunks": n, "n_components": n_comp, "components": components}


def save_interpret_json(data: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def load_interpret_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))
