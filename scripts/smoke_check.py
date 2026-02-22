#!/usr/bin/env python3
"""Quick smoke check: config loads, pipeline imports, and (optional) Ollama reachable."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def main() -> int:
    print("Smoke check ...")
    # Config
    from src.utils.config import load_yaml
    pconf = load_yaml(PROJECT_ROOT / "configs" / "pipeline.yaml")
    assert "llm_config" in pconf
    assert "tts_config" in pconf
    print("  configs/pipeline.yaml OK")

    # Pipeline import (does not load heavy models until first run)
    from src.pipeline.run_inference import run_pipeline
    print("  pipeline import OK")

    # Ollama
    import socket
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.settimeout(1.0)
        s.connect(("127.0.0.1", 11434))
        s.close()
        print("  Ollama reachable at 127.0.0.1:11434")
    except (OSError, socket.error):
        print("  Ollama not running (optional; HF fallback will be used)")

    print("Smoke check done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
