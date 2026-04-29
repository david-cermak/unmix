# unmix

Orthogonal concept extractor: run **ICA** on **Ollama** chunk embeddings over a markdown wiki. Spec: [SPEC.md](SPEC.md). Roadmap: [PLAN.md](PLAN.md).

## Requirements

- Python 3.11+
- [Ollama](https://ollama.com/) with an embedding model pulled, for example:

```bash
ollama pull qwen3-embedding:4b
```

## Install

```bash
cd /path/to/unmix
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

## Run on the bundled wiki path

This repo includes a sample corpus under `ext/wiki` (recursive `.md` files):

```bash
unmix run --input ext/wiki --data-dir data --max-files 20 --up-to embed
```

Run the full pipeline (calls Ollama once per chunk; can take a while):

```bash
export OLLAMA_HOST=http://127.0.0.1:11434   # optional
unmix run --input ext/wiki --data-dir data
```

Re-inspect saved artifacts:

```bash
unmix inspect pca --data-dir data
unmix inspect ica --data-dir data --component 0
```

## Environment variables

| Variable | Meaning |
|----------|---------|
| `OLLAMA_HOST` | Ollama base URL (default `http://127.0.0.1:11434`) |
| `UNMIX_EMBED_MODEL` | Embedding model name (default `qwen3-embedding:4b`) |
| `UNMIX_MAX_FILES` | Cap on `.md` files ingested when `--max-files` is omitted |
| `OLLAMA_OFFLINE` | If `1` / `true`, `unmix run` refuses the embed stage (for CI) |
| `UNMIX_WIKI` | Set to `1` to enable integration tests against `ext/wiki` |

## Tests

```bash
pytest -q
# optional wiki ingest test (no Ollama):
UNMIX_WIKI=1 UNMIX_MAX_FILES=5 pytest -q -m integration
```

Embedding integration tests are skipped when `OLLAMA_OFFLINE=1` (default in `pytest` without Ollama).
