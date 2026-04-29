from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console

from unmix.chunk import chunk_documents, inspect_chunks, load_chunks_jsonl, save_chunks_jsonl
from unmix.config import Config, artifact_paths
from unmix.embed import (
    embed_chunks_ollama,
    load_embed_meta,
    load_embeddings,
    ping_ollama,
    save_embed_meta,
    save_embeddings,
)
from unmix.ingest import ingest_wiki, inspect_ingest, save_ingest_jsonl
from unmix.interpret import interpret_components, load_interpret_json, save_interpret_json
from unmix.reduce import fit_fastica, fit_pca, load_ica_bundle, load_pca_bundle, save_ica_bundle, save_pca_bundle
from unmix import inspect_utils

app = typer.Typer(no_args_is_help=True, help="Orthogonal concept extractor (ICA on embeddings)")
inspect_app = typer.Typer(no_args_is_help=True, help="Re-inspect saved run artifacts")
app.add_typer(inspect_app, name="inspect")

STAGES = ("ingest", "chunk", "embed", "pca", "ica", "interpret")


def _stage_index(name: str) -> int:
    try:
        return STAGES.index(name.lower())
    except ValueError as e:
        raise typer.BadParameter(f"--up-to must be one of: {', '.join(STAGES)}") from e


@app.command("run")
def cmd_run(
    input_dir: Path = typer.Option(..., "--input", "-i", help="Root directory of markdown wiki"),
    data_dir: Path = typer.Option(Path("data"), "--data-dir", "-d", help="Artifact output directory"),
    up_to: str = typer.Option("interpret", "--up-to", help="Last pipeline stage to run"),
    ollama_host: Optional[str] = typer.Option(None, "--ollama-host", envvar="OLLAMA_HOST"),
    embed_model: Optional[str] = typer.Option(None, "--embed-model", envvar="UNMIX_EMBED_MODEL"),
    max_files: Optional[int] = typer.Option(None, "--max-files", help="Cap .md files (also UNMIX_MAX_FILES)"),
    pca_components: Optional[int] = typer.Option(None, "--pca-components"),
    ica_components: Optional[int] = typer.Option(None, "--ica-components"),
) -> None:
    end = _stage_index(up_to)
    cfg = Config()
    if ollama_host:
        cfg.ollama_host = ollama_host
    if embed_model:
        cfg.embed_model = embed_model
    if pca_components is not None:
        cfg.pca_components = pca_components
    if ica_components is not None:
        cfg.ica_components = ica_components

    mf = max_files
    if mf is None and (v := os.environ.get("UNMIX_MAX_FILES")):
        mf = int(v)

    console = Console()
    paths = artifact_paths(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)

    docs = ingest_wiki(input_dir.resolve(), max_files=mf)
    if end >= 0:
        save_ingest_jsonl(docs, paths["ingest"])
        inspect_ingest(docs, console)

    if end >= 1:
        chunks = chunk_documents(docs, cfg.min_chunk_len)
        save_chunks_jsonl(chunks, paths["chunks"])
        inspect_chunks(chunks, console, plot_path=data_dir / "chunk_lengths.png")

    if end >= 2:
        if os.environ.get("OLLAMA_OFFLINE", "").lower() in ("1", "true", "yes"):
            raise typer.Exit("OLLAMA_OFFLINE is set; refusing to call Ollama. Unset to run embed.")
        chunks = load_chunks_jsonl(paths["chunks"])
        ping_ollama(cfg.ollama_host)
        X, meta = embed_chunks_ollama(chunks, cfg, console)
        meta["chunk_ids"] = [c["chunk_id"] for c in chunks]
        inspect_utils.print_embed_summary(X, console)
        save_embeddings(paths["embed"], X, meta["chunk_ids"])
        save_embed_meta(paths["embed_meta"], meta)
        heat = data_dir / "cosine_sample.png"
        inspect_utils.plot_cosine_sample_heatmap(X, heat)
        console.print(f"  Wrote cosine heatmap: [cyan]{heat}[/cyan]")

    if end >= 3:
        X, chunk_ids = load_embeddings(paths["embed"])
        pca, X_pca = fit_pca(X, cfg)
        inspect_utils.print_pca_summary(pca, console)
        save_pca_bundle(paths["pca"], pca, X_pca, X, chunk_ids)
        inspect_utils.plot_scree(pca, data_dir / "pca_scree.png")
        inspect_utils.plot_cumulative_variance(pca, data_dir / "pca_cumulative.png")
        inspect_utils.plot_pca_scatter_2d(X_pca, data_dir / "pca_scatter_2d.png")
        console.print("  Wrote PCA plots under data dir.")

    if end >= 4:
        bundle = load_pca_bundle(paths["pca"])
        X_pca = bundle["X_pca"]
        chunk_ids = list(bundle["chunk_ids"])
        ica, S = fit_fastica(X_pca, cfg)
        save_ica_bundle(paths["ica"], ica, S, chunk_ids)
        inspect_utils.print_ica_table(S, console)
        console.print(f"  Saved ICA bundle: [cyan]{paths['ica']}[/cyan]")

    if end >= 5:
        ica_b = load_ica_bundle(paths["ica"])
        S = ica_b["S"]
        chunk_ids = list(ica_b["chunk_ids"])
        chunks = load_chunks_jsonl(paths["chunks"])
        id_to_chunk = {c["chunk_id"]: c for c in chunks}
        missing = [cid for cid in chunk_ids if cid not in id_to_chunk]
        if missing:
            raise typer.Exit(f"missing {len(missing)} chunk_ids in chunks file; re-run chunk+embed.")
        ordered = [id_to_chunk[cid] for cid in chunk_ids]
        report = interpret_components(S, ordered, cfg.top_k)
        save_interpret_json(report, paths["interpret"])
        console.print(f"[bold]Interpret[/bold]: wrote [cyan]{paths['interpret']}[/cyan]")


@inspect_app.command("pca")
def cmd_inspect_pca(
    data_dir: Path = typer.Option(Path("data"), "--data-dir", "-d"),
) -> None:
    console = Console()
    paths = artifact_paths(data_dir)
    if not paths["pca"].exists():
        raise typer.Exit(f"missing {paths['pca']}; run unmix run --up-to pca first")
    bundle = load_pca_bundle(paths["pca"])
    pca = bundle["pca"]
    X_pca = bundle["X_pca"]
    inspect_utils.print_pca_summary(pca, console)
    console.print(f"  X_pca shape: {tuple(X_pca.shape)}")
    meta_path = paths["embed_meta"]
    if meta_path.exists():
        meta = load_embed_meta(meta_path)
        console.print(f"  Embed meta: model={meta.get('embed_model')} dim={meta.get('embed_dim')}")


@inspect_app.command("ica")
def cmd_inspect_ica(
    data_dir: Path = typer.Option(Path("data"), "--data-dir", "-d"),
    component: Optional[int] = typer.Option(None, "--component", "-c", help="Drill into one component"),
) -> None:
    console = Console()
    paths = artifact_paths(data_dir)
    if not paths["ica"].exists():
        raise typer.Exit(f"missing {paths['ica']}; run unmix run --up-to ica first")
    bundle = load_ica_bundle(paths["ica"])
    S = bundle["S"]
    chunk_ids = list(bundle["chunk_ids"])
    inspect_utils.print_ica_table(S, console)

    if component is None:
        return

    report_path = paths["interpret"]
    if report_path.exists():
        report = load_interpret_json(report_path)
    else:
        chunks = load_chunks_jsonl(paths["chunks"])
        id_to_chunk = {c["chunk_id"]: c for c in chunks}
        ordered = [id_to_chunk[cid] for cid in chunk_ids]
        cfg = Config()
        report = interpret_components(S, ordered, cfg.top_k)
    comps = report["components"]
    if component < 0 or component >= len(comps):
        raise typer.Exit(f"component must be in [0, {len(comps) - 1}]")
    c = comps[component]
    console.print(f"\n[bold]Component {component}[/bold] skew={c['skewness']:.4f} kurtosis_excess={c['kurtosis_excess']:.4f}")
    console.print("[bold]Top activations[/bold]")
    for row in c["top"]:
        console.print(f"  {row['activation']:.4f}  {row['chunk_id']}")
        console.print(f"    {row['text'][:240].replace(chr(10), ' ')}…")
    console.print("[bold]Bottom activations[/bold]")
    for row in c["bottom"]:
        console.print(f"  {row['activation']:.4f}  {row['chunk_id']}")
        console.print(f"    {row['text'][:240].replace(chr(10), ' ')}…")

    hist = data_dir / f"ica_hist_{component}.png"
    inspect_utils.plot_ica_activation_hist(S, component, hist)
    console.print(f"  Wrote histogram: [cyan]{hist}[/cyan]")


def main() -> None:
    app()


if __name__ == "__main__":
    main()
