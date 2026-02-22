#!/usr/bin/env python3
"""
Simulate a user: run pipeline with text input, print transcript/translation/answer, verify audio.
Usage: from project root: python scripts/cli_test_pipeline.py
"""
from __future__ import annotations

import sys
import wave
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Simulate user: one question, reply in Hindi
INPUT_QUESTION = "Who is the main actor of the movie Titanic?"
TARGET_LANG = "hin_Deva"
OUTPUT_WAV = PROJECT_ROOT / "artifacts" / "outputs" / "cli_test_reply.wav"


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    from src.pipeline.run_inference import run_pipeline

    OUTPUT_WAV.parent.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("CLI SIMULATION – user question (text input)")
    print("=" * 60)
    print("Input (user question):", INPUT_QUESTION)
    print("Reply language:", TARGET_LANG)
    print()

    result = run_pipeline(
        input_text=INPUT_QUESTION,
        pipeline_config_path=str(PROJECT_ROOT / "configs" / "pipeline.yaml"),
        output_language_override=TARGET_LANG,
        output_audio_path=str(OUTPUT_WAV),
        device="cpu",
        strict_real=False,
    )

    print("--- TRANSCRIPT (ASR text / input) ---")
    print(result.get("asr_text", ""))
    print()
    print("--- QUESTION (ENGLISH) ---")
    print(result.get("question_english", ""))
    print()
    print("--- ANSWER (ENGLISH) ---")
    print(result.get("answer_english", ""))
    print()
    print("--- ANSWER (TRANSLATED – target language) ---")
    print(result.get("answer_target_language", ""))
    print()
    print("--- AUDIO FILE ---")
    out_path = result.get("output_audio_path", "")
    print("Path:", out_path)

    p = Path(out_path)
    if p.exists():
        try:
            with wave.open(str(p), "rb") as w:
                sr = w.getframerate()
                nch = w.getnchannels()
                nframes = w.getnframes()
                dur = nframes / sr if sr else 0
            print("  Sample rate:", sr, "Hz")
            print("  Channels:", nch)
            print("  Frames:", nframes)
            print("  Duration: {:.2f} s".format(dur))
        except Exception as e:
            print("  (wave info failed:", e, ")")
        print("  File size:", p.stat().st_size, "bytes")
    else:
        print("  NOT FOUND")
        sys.exit(1)

    print()
    print("=" * 60)
    print("Done. Audio file:", p.resolve())
    print("=" * 60)


if __name__ == "__main__":
    main()
