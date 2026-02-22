#!/usr/bin/env python3
"""
TTS diagnostic using MMS-TTS (Coqui): one synthesis with progress steps.
Download progress bar comes from the library. Usage: python3 scripts/check_tts_mms.py
"""
from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

OUTPUT_WAV = PROJECT_ROOT / "artifacts" / "outputs" / "check_tts_mms.wav"
# Coqui expects 4-part names: type/language/dataset/model (progress bar shown on download)
COQUI_MODEL = "tts_models/en/ljspeech/vits"
CHECK_TEXT = "Hello, this is a TTS test."


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    def log(msg: str) -> None:
        print(msg, flush=True)

    log("TTS diagnostic: Coqui TTS (with progress bar)")
    log("=" * 60)
    log("Model: " + COQUI_MODEL)
    log("(First run will download the model; progress bar below.)")
    log("(Requires espeak-ng: brew install espeak-ng)")
    log("")

    log("[1/3] Loading TTS model...")
    from src.tts.speak import SpeechSynthesizer

    tts = SpeechSynthesizer(COQUI_MODEL, device="cpu")
    log("[1/3] Model loaded.")
    log("")

    log("[2/3] Synthesizing...")
    OUTPUT_WAV.parent.mkdir(parents=True, exist_ok=True)
    try:
        tts.synthesize_to_file(CHECK_TEXT, str(OUTPUT_WAV), language_code="eng_Latn")
    except Exception as e:
        log("Error: " + str(e))
        sys.exit(1)
    log("[2/3] Done.")
    log("")

    log("[3/3] Output:")
    if OUTPUT_WAV.exists():
        size = OUTPUT_WAV.stat().st_size
        log("  File: " + str(OUTPUT_WAV))
        log("  Size: " + str(size) + " bytes")
    else:
        log("  (no file written)")
    log("=" * 60)
    log("Done. Play the WAV to confirm speech.")


if __name__ == "__main__":
    main()
