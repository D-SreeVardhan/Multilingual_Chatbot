from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from src.utils.paths import resolve_path


def load_yaml(path: str | Path) -> dict[str, Any]:
    path_obj = resolve_path(path)
    with path_obj.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}

