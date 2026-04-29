from __future__ import annotations

import json
from pathlib import Path
from typing import Iterator

from rich.console import Console
from rich.table import Table


def iter_markdown_files(root: Path, max_files: int | None = None) -> Iterator[Path]:
    root = root.resolve()
    n = 0
    for path in sorted(root.rglob("*.md")):
        if path.is_file():
            yield path
            n += 1
            if max_files is not None and n >= max_files:
                break


def read_document(path: Path) -> dict[str, str]:
    raw = path.read_text(encoding="utf-8", errors="replace")
    return {"path": str(path.resolve()), "raw_text": raw}


def ingest_wiki(root: Path, max_files: int | None = None) -> list[dict[str, str]]:
    docs: list[dict[str, str]] = []
    for path in iter_markdown_files(root, max_files=max_files):
        docs.append(read_document(path))
    return docs


def save_ingest_jsonl(docs: list[dict[str, str]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for d in docs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")


def load_ingest_jsonl(path: Path) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def inspect_ingest(docs: list[dict[str, str]], console: Console, preview_chars: int = 120) -> None:
    console.print(f"[bold]Ingest[/bold]: {len(docs)} markdown files")
    if not docs:
        return
    sizes = [len(d["raw_text"]) for d in docs]
    console.print(f"  Total chars: {sum(sizes):,}  min/median/max: {min(sizes)} / {sorted(sizes)[len(sizes)//2]} / {max(sizes)}")
    table = Table("path", "chars", "preview", show_header=True)
    for d in docs[:15]:
        prev = d["raw_text"][:preview_chars].replace("\n", " ")
        if len(d["raw_text"]) > preview_chars:
            prev += "…"
        table.add_row(d["path"][-60:], str(len(d["raw_text"])), prev)
    console.print(table)
    if len(docs) > 15:
        console.print(f"  … and {len(docs) - 15} more files")
