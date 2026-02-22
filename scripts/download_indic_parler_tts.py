#!/usr/bin/env python3
"""
Pre-download Indic Parler-TTS model and tokenizers to the Hugging Face cache.
Run this once when you have a stable connection; the app will then use the cache
and won't need to download during requests.

Usage (from project root):
  python3 scripts/download_indic_parler_tts.py

Requires: pip install huggingface_hub transformers
Optional: pip install tqdm (for progress bar)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

PARLER_INDIC_MODEL_ID = "ai4bharat/indic-parler-tts-pretrained"


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    print("Indic Parler-TTS: pre-download to cache")
    print("=" * 60)
    print("Model:", PARLER_INDIC_MODEL_ID)
    print("(First run downloads ~3.75 GB; progress below. Interrupt with Ctrl+C; re-run to resume.)")
    print()

    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        print("Error: huggingface_hub not installed. Run: pip install huggingface_hub")
        sys.exit(1)

    # 1) Download main model repo (big file; progress bar from huggingface_hub)
    print("[1/3] Downloading model repo (this may take a while)...")
    try:
        cache_dir = snapshot_download(
            PARLER_INDIC_MODEL_ID,
            local_files_only=False,
            tqdm_class=None,  # use library default (tqdm if available)
        )
        print("      Cached at:", cache_dir)
    except Exception as e:
        print("      Failed:", e)
        sys.exit(1)

    # 2) Resolve description tokenizer repo from config
    config_path = Path(cache_dir) / "config.json"
    if not config_path.exists():
        print("[2/3] No config.json in snapshot; skipping description tokenizer pre-download.")
        desc_repo = None
    else:
        try:
            with open(config_path, encoding="utf-8") as f:
                config = json.load(f)
            text_encoder = config.get("text_encoder")
            if isinstance(text_encoder, dict):
                desc_repo = text_encoder.get("_name_or_path")
            else:
                desc_repo = getattr(text_encoder, "_name_or_path", None) if text_encoder is not None else None
        except Exception as e:
            print("[2/3] Could not read config:", e)
            desc_repo = None

    if desc_repo and desc_repo != PARLER_INDIC_MODEL_ID:
        print("[2/3] Downloading description tokenizer repo:", desc_repo)
        try:
            snapshot_download(desc_repo)
        except Exception as e:
            print("      Warning:", e)
    else:
        print("[2/3] Description tokenizer same as model repo; already cached.")

    # 3) Ensure tokenizers are in cache (small downloads)
    print("[3/3] Caching tokenizers...")
    try:
        from transformers import AutoTokenizer
        AutoTokenizer.from_pretrained(PARLER_INDIC_MODEL_ID)
        if desc_repo and desc_repo != PARLER_INDIC_MODEL_ID:
            AutoTokenizer.from_pretrained(desc_repo)
        print("      Tokenizers cached.")
    except Exception as e:
        print("      Tokenizer cache warning:", e)

    print()
    print("=" * 60)
    print("Done. You can run the app; Indic Parler-TTS will load from cache.")


if __name__ == "__main__":
    main()
