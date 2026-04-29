# unmix implementation plan

Phased checklist for the orthogonal-concept PoC. Spec: [SPEC.md](SPEC.md).

## Phase 1 — Scaffold

- `pyproject.toml` with `[project.scripts]` → `unmix`
- `src/unmix/` package + `config.py`
- `unmix --help` works after `pip install -e .`

## Phase 2 — Ingest and chunk

- `ingest.py`: recursive `.md` → `{path, raw_text}`
- `chunk.py`: paragraphs / `##` sections; `MIN_CHUNK_LEN`
- Artifacts under `data/` (or `--data-dir`); Rich inspect output for stages 1–2

## Phase 3 — Embed (Ollama)

- `embed.py`: `POST /api/embeddings`, normalize rows, save `npz` + metadata JSON
- `unmix run --input … --up-to embed`
- Inspect: shape, norm check, sample cosine heatmap

## Phase 4 — PCA and FastICA

- `reduce.py`: PCA on centered `X`, then `FastICA` on `X_pca`
- Persist models + arrays (`joblib` / `npz`) for `inspect pca` / `inspect ica`

## Phase 5 — Interpret

- `interpret.py`: top/bottom chunks per component, skewness
- `unmix run … --up-to interpret` (default full run)

## Phase 6 — Tests and docs

- Pytest: unit tests (chunk, normalize, PCA/ICA on toy matrix)
- Optional integration: `ext/wiki` when `UNMIX_WIKI=1`, cap with `UNMIX_MAX_FILES`
- Embed tests skip when `OLLAMA_OFFLINE=1` (default in CI)
- [README.md](README.md): install, `ext/wiki` example, Ollama model pull

## Dev corpus

Local wiki for manual runs and integration tests: [ext/wiki](ext/wiki) (recursive `.md`).
