from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


@dataclass(frozen=True)
class ChunkConfig:
    max_lines: int = 80
    overlap: int = 20            # shared lines between neighbours so definitions are not split
    min_nonempty_lines: int = 5  # drop chunks that are mostly blank


def read_manifest(manifest_path: Path) -> list[dict]:
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")

    records: list[dict] = []
    with manifest_path.open("r", encoding="utf-8") as f:
        for i, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise ValueError(f"Bad JSON on line {i} of {manifest_path}: {e}") from e
    return records


def _read_text_file(path: Path) -> str:
    # repos carry mixed encodings, so fall back instead of crashing
    try:
        return path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return path.read_text(encoding="latin-1", errors="replace")


def chunk_text_lines(
    text: str,
    rel_path: str,
    cfg: ChunkConfig,
) -> Iterable[dict]:
    """Slide a window over the lines. chunk_id is rel_path plus the 1-indexed line range."""
    lines = text.splitlines()
    n = len(lines)
    if n == 0:
        return []

    chunks: list[dict] = []
    step = max(1, cfg.max_lines - cfg.overlap)

    start = 0
    while start < n:
        end = min(n, start + cfg.max_lines)
        chunk_lines = lines[start:end]

        nonempty = sum(1 for ln in chunk_lines if ln.strip())
        if nonempty >= cfg.min_nonempty_lines:
            start_line = start + 1
            end_line = end
            chunk_text = "\n".join(chunk_lines).strip("\n")

            chunk_id = f"{rel_path}:{start_line}-{end_line}"
            chunks.append(
                {
                    "chunk_id": chunk_id,
                    "rel_path": rel_path,
                    "start_line": start_line,
                    "end_line": end_line,
                    "text": chunk_text,
                }
            )

        if end == n:
            break
        start += step

    return chunks


def build_chunks_from_manifest(
    manifest_path: Path,
    cfg: ChunkConfig,
    include_ext: set[str] | None = None,
) -> list[dict]:
    """Chunk every file in the manifest, optionally narrowed to include_ext."""
    records = read_manifest(manifest_path)
    out: list[dict] = []

    for rec in records:
        abs_path = Path(rec["abs_path"])
        rel_path = rec["rel_path"]
        ext = rec.get("ext", "").lower()

        if include_ext is not None and ext not in include_ext:
            continue

        if not abs_path.exists() or not abs_path.is_file():
            continue

        text = _read_text_file(abs_path)
        out.extend(chunk_text_lines(text=text, rel_path=rel_path, cfg=cfg))

    return out


def write_jsonl(records: list[dict], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
