"""Project root and path resolution. Use this so scripts work from any CWD."""

from __future__ import annotations

from pathlib import Path

# Project root: directory containing configs/, data/, scripts/, src/
PROJECT_ROOT = Path(__file__).resolve().parents[2]


def resolve_path(path: str | Path) -> Path:
    """Resolve path relative to PROJECT_ROOT if not absolute."""
    p = Path(path)
    if p.is_absolute():
        return p
    return (PROJECT_ROOT / p).resolve()
