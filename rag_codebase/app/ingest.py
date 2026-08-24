from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional


DEFAULT_ALLOWED_EXTENSIONS = {
    ".py", ".ipynb",
    ".js", ".jsx", ".ts", ".tsx",
    ".java", ".kt",
    ".go",
    ".rs",
    ".cpp", ".cc", ".c", ".h", ".hpp",
    ".cs",
    ".uproject",
    ".uplugin",
    ".php",
    ".rb",
    ".swift",
    ".scala",
    ".sql",
    ".md", ".rst", ".txt",
    ".yaml", ".yml", ".toml", ".ini",
    ".json",
    ".sh", ".bash",
    ".dockerfile",
}

DEFAULT_IGNORE_DIRS = {
    ".git", ".github",
    "node_modules",
    "dist", "build", "out", ".next",
    ".venv", "venv", "__pycache__",
    ".idea", ".vscode",
    "target", ".gradle",
    ".pytest_cache", ".mypy_cache", ".ruff_cache",
    "coverage", ".coverage",
    "Binaries",
    "DerivedDataCache",
    "Intermediate",
    "Saved"
}

DEFAULT_IGNORE_FILE_NAMES = {
    "package-lock.json", "yarn.lock", "pnpm-lock.yaml",
    ".DS_Store",
}


@dataclass(frozen=True)
class IngestConfig:
    allowed_extensions: set[str]
    ignore_dirs: set[str]
    ignore_file_names: set[str]
    max_bytes: int = 400_000


def _is_probably_binary(path: Path, sniff_bytes: int = 2048) -> bool:
    """NUL bytes near the start mean binary."""
    try:
        with path.open("rb") as f:
            chunk = f.read(sniff_bytes)
        return b"\x00" in chunk
    except Exception:
        return True  # unreadable counts as binary


def _is_ignored_dir(dir_name: str, cfg: IngestConfig) -> bool:
    return dir_name in cfg.ignore_dirs


def _is_allowed_file(path: Path, cfg: IngestConfig) -> bool:
    name = path.name

    if name in cfg.ignore_file_names:
        return False

    # Dockerfile has no extension
    if name == "Dockerfile":
        return True

    ext = path.suffix.lower()
    if ext not in cfg.allowed_extensions:
        return False

    try:
        size = path.stat().st_size
    except Exception:
        return False

    if size <= 0 or size > cfg.max_bytes:
        return False

    if _is_probably_binary(path):
        return False

    return True


def scan_repo(
    repo_path: Path,
    include_ext: Optional[Iterable[str]] = None,
    max_bytes: int = 400_000,
    cfg: Optional[IngestConfig] = None,
) -> list[dict]:
    """
    Walk a repo and return one manifest entry per indexable file.
    Each entry has abs_path, rel_path, ext, and bytes.
    """
    if not repo_path.exists() or not repo_path.is_dir():
        raise ValueError(f"repo_path must be an existing directory: {repo_path}")

    allowed_ext = set(DEFAULT_ALLOWED_EXTENSIONS)
    if include_ext is not None:
        allowed_ext = {e if e.startswith(".") else f".{e}" for e in include_ext}

    cfg = cfg or IngestConfig(
        allowed_extensions=allowed_ext,
        ignore_dirs=set(DEFAULT_IGNORE_DIRS),
        ignore_file_names=set(DEFAULT_IGNORE_FILE_NAMES),
        max_bytes=max_bytes,
    )

    out: list[dict] = []

    for root, dirs, files in os.walk(repo_path):
        root_path = Path(root)

        # in-place edit prunes the walk
        dirs[:] = [d for d in dirs if not _is_ignored_dir(d, cfg)]

        for fn in files:
            p = root_path / fn
            if not p.is_file():
                continue

            if not _is_allowed_file(p, cfg):
                continue

            try:
                rel = str(p.relative_to(repo_path))
                size = p.stat().st_size
            except Exception:
                continue

            out.append(
                {
                    "abs_path": str(p.resolve()),
                    "rel_path": rel.replace("\\", "/"),
                    "ext": p.suffix.lower() if p.name != "Dockerfile" else "Dockerfile",
                    "bytes": int(size),
                }
            )

    out.sort(key=lambda r: r["rel_path"])
    return out
