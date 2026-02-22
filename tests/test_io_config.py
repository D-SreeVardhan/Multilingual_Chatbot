"""Tests for io and config utilities."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pytest


def test_read_jsonl_empty_path(tmp_path: Path) -> None:
    from src.utils.io import read_jsonl
    p = tmp_path / "nonexistent.jsonl"
    assert not p.exists()
    assert read_jsonl(p) == []


def test_read_jsonl(tmp_path: Path) -> None:
    from src.utils.io import read_jsonl, write_jsonl
    p = tmp_path / "out.jsonl"
    rows = [{"a": 1}, {"b": 2}]
    write_jsonl(p, rows)
    assert read_jsonl(p) == rows


def test_load_yaml_resolves_from_project_root() -> None:
    from src.utils.config import load_yaml
    from src.utils.paths import PROJECT_ROOT
    p = PROJECT_ROOT / "configs" / "pipeline.yaml"
    if not p.exists():
        pytest.skip("configs/pipeline.yaml not found")
    conf = load_yaml("configs/pipeline.yaml")
    assert isinstance(conf, dict)
    assert "asr_config" in conf
