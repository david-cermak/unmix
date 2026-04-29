from __future__ import annotations

import json
import re
from pathlib import Path

from rich.console import Console
from rich.table import Table

# Split on lines that start a level-2 ATX heading (##), not ### or higher.
_SECTION_START = re.compile(r"(?m)^(?=##(?!#))")


def strip_frontmatter(text: str) -> str:
    if not text.startswith("---"):
        return text
    lines = text.splitlines()
    for i in range(1, min(len(lines), 400)):
        if lines[i].strip() == "---":
            return "\n".join(lines[i + 1 :]).lstrip("\n")
    return text


def split_sections(text: str) -> list[str]:
    text = text.strip()
    if not text:
        return []
    parts = [p.strip() for p in _SECTION_START.split(text) if p.strip()]
    return parts if parts else [text]


def split_paragraphs(block: str) -> list[str]:
    return [p.strip() for p in re.split(r"\n\s*\n+", block) if p.strip()]


def chunk_documents(docs: list[dict[str, str]], min_chunk_len: int) -> list[dict[str, str]]:
    """Produce chunk records: chunk_id, source_path, text."""
    chunks: list[dict[str, str]] = []
    for doc in docs:
        body = strip_frontmatter(doc["raw_text"])
        sections = split_sections(body)
        local_i = 0
        for sec in sections:
            paras = split_paragraphs(sec)
            if not paras:
                continue
            for para in paras:
                if len(para) < min_chunk_len:
                    continue
                cid = f"{doc['path']}::{local_i}"
                local_i += 1
                chunks.append({"chunk_id": cid, "source_path": doc["path"], "text": para})
    return chunks


def save_chunks_jsonl(chunks: list[dict[str, str]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")


def load_chunks_jsonl(path: Path) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def inspect_chunks(chunks: list[dict[str, str]], console: Console, plot_path: Path | None = None) -> None:
    console.print(f"[bold]Chunk[/bold]: {len(chunks)} chunks")
    if not chunks:
        return
    lengths = [len(c["text"]) for c in chunks]
    console.print(
        f"  Length chars: min/median/max = {min(lengths)} / {sorted(lengths)[len(lengths)//2]} / {max(lengths)}"
    )
    table = Table("chunk_id", "len", "text preview", show_header=True)
    for c in chunks[:10]:
        prev = c["text"][:100].replace("\n", " ")
        if len(c["text"]) > 100:
            prev += "…"
        table.add_row(c["chunk_id"][-40:], str(len(c["text"])), prev)
    console.print(table)
    if len(chunks) > 10:
        console.print(f"  … and {len(chunks) - 10} more chunks")

    if plot_path is not None:
        from unmix.inspect_utils import plot_chunk_length_hist

        plot_chunk_length_hist(lengths, plot_path)
        console.print(f"  Wrote length histogram: [cyan]{plot_path}[/cyan]")
