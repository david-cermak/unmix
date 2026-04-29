# Orthogonal Concept Extractor — PoC Spec

## Goal

Extract independent or orthogonal concepts from a personal wiki (markdown files) using ICA on LLM embeddings, with inspection at every stage.

## Pipeline

| Stage | Step | Inspect |
|-------|------|---------|
| 1 | Ingest | file count, sizes, preview |
| 2 | Chunk | chunk count, length distribution |
| 3 | Embed | matrix shape, norms, cosine sample |
| 4 | PCA | scree, 2D/3D scatter, cumulative variance |
| 5 | ICA | kurtosis, histograms, top chunks per component |
| 6 | Interpret | top/bottom chunks, skewness, optional labels |

Flow: **Ingest → Chunk → Embed → PCA → ICA → Interpret** (each stage has matching inspect output).

## Stages

### 1. Ingest

- Read all `.md` files from a directory (recursive).
- **Output:** list of `{path, raw_text}`.
- **Inspect:** file count, sizes, preview.

### 2. Chunk

- Split each doc into paragraphs or `##`-delimited sections.
- Skip chunks shorter than `MIN_CHUNK_LEN` (default 20 chars).
- **Output:** list of `{chunk_id, source_path, text}`.
- **Inspect:** chunk count, length distribution histogram.

### 3. Embed

- Encode each chunk to a vector via **Ollama**: prefer `POST /api/embed` with `input` (response field `embeddings`), fall back to legacy `POST /api/embeddings` with `prompt` (field `embedding`). Default model `qwen3-embedding:4b`. Base URL configurable (e.g. `http://127.0.0.1:11434`). Embedding dimension is taken from the API response (Qwen3-Embedding supports Matryoshka-style sizes) and stored in run metadata so later stages stay consistent.
- **Output:** matrix `X` of shape `(n_chunks, embed_dim)`, row-wise L2-normalized.
- **Inspect:** matrix shape, mean/std per dimension (sample), pairwise cosine similarity heatmap (sample).

### 4. PCA

- Center `X`, fit PCA.
- **Output:** `X_pca`, explained variance ratios, components.
- **Inspect:** scree plot, 2D/3D scatter of chunks, cumulative variance.

### 5. ICA

- Apply **FastICA** (scikit-learn) on `X_pca`, e.g. 20–50 components.
- **Output:** `S` (activations per chunk per component), unmixing / mixing as returned by the estimator.
- **Inspect:** per-component kurtosis, activation histograms, top-k chunks per component.

### 6. Interpret

- For each ICA component: show top-k and bottom-k activating chunks.
- Score uni-directionality: skewness of the activation distribution (higher often means more interpretable direction).
- Optionally: LLM-label each component from top chunks (out of minimal PoC scope unless wired).
- **Inspect:** component summary table, coherence-style scores.

## Tech stack (minimal)

- Python 3.11+
- **Ollama** (HTTP) — embeddings
- **scikit-learn** — PCA, FastICA
- **numpy**, **scipy** — arrays and stats
- **matplotlib** — inspection plots
- **rich** — terminal tables
- **httpx** — Ollama client
- **typer** — CLI

## File structure

Implementation lives under `src/unmix/`:

```text
src/unmix/
├── main.py           # CLI: run full pipeline or --up-to STAGE; inspect subcommands
├── ingest.py         # stage 1
├── chunk.py          # stage 2
├── embed.py          # stage 3
├── reduce.py         # stage 4 (PCA) + stage 5 (ICA)
├── interpret.py      # stage 6
├── inspect_utils.py  # shared inspection / plots
├── config.py         # paths, Ollama, n_components, thresholds
└── (default) data/   # run artifacts (npz, joblib, json) — gitignored
```

## CLI

```bash
unmix run --input ./wiki --up-to embed    # stages 1–3
unmix run --input ./wiki                  # full pipeline
unmix inspect pca --data-dir ./data
unmix inspect ica --data-dir ./data --component 7
```

## Config (defaults)

```python
OLLAMA_HOST = "http://127.0.0.1:11434"
EMBED_MODEL = "qwen3-embedding:4b"
PCA_COMPONENTS = 50          # capped by n_samples / n_features as needed
ICA_COMPONENTS = 30
MIN_CHUNK_LEN = 20
TOP_K = 5                    # chunks per component to display
```

## Inspection checklist

| Stage | What to verify |
|-------|------------------|
| Ingest | No empty files; encoding OK |
| Chunk | Reasonable count (100–10k); no degenerate splits |
| Embed | No NaN/inf; vectors roughly unit norm |
| PCA | First ~50 components capture substantial variance |
| ICA | Components show kurtosis away from Gaussian |
| Interpret | Top chunks per component share a plausible theme |

## Out of scope (PoC)

- SAE / overcomplete decomposition
- Causal validation
- GPU inference for its own sake
- Web UI
- Incremental wiki updates
