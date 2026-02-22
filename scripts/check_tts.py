#!/usr/bin/env python3
"""
Diagnostic script for Indic Parler-TTS: run one synthesis with a known-good prompt,
print backend, description tokenizer source, audio shape/length, sample rate, file size.
Usage: from project root: python scripts/check_tts.py
"""
from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# README example: Hindi prompt and description
CHECK_PROMPT = "अरे, तुम आज कैसे हो?"
CHECK_LANG = "hin_Deva"
OUTPUT_WAV = PROJECT_ROOT / "artifacts" / "outputs" / "check_tts.wav"


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    from src.tts.speak import (
        PARLER_INDIC_MODEL_ID,
        PARLER_LANG_DESCRIPTIONS,
        _get_parler_indic_model,
    )

    import torch

    def log(msg: str) -> None:
        print(msg, flush=True)

    log("TTS diagnostic: Indic Parler-TTS single synthesis")
    log("=" * 60)
    log("(If you see 'Flash attention 2 is not installed', that's normal; default attention is used.)")
    log("")
    log("Backend: AI4Bharat Indic Parler-TTS")
    log("Model ID: " + PARLER_INDIC_MODEL_ID)
    log("")
    log("Loading model (first run may download ~3.5 GB; can take several minutes)...")

    model, tokenizer, description_tokenizer = _get_parler_indic_model(
        PARLER_INDIC_MODEL_ID, "cpu"
    )
    log("Model loaded.")
    text_encoder = getattr(model.config, "text_encoder", None)
    desc_source = (
        getattr(text_encoder, "_name_or_path", None) if text_encoder is not None else None
    )
    log("Description tokenizer source: " + (desc_source or "(fallback to model_id)"))
    log("")
    log("Generating audio (may take 1–2 min on CPU)...")

    description = PARLER_LANG_DESCRIPTIONS.get(
        CHECK_LANG, PARLER_LANG_DESCRIPTIONS.get("hin_Deva", "")
    )
    dev = next(model.parameters()).device
    desc_ids = description_tokenizer(
        description, return_tensors="pt", truncation=True, max_length=512
    ).to(dev)
    prompt_ids = tokenizer(
        CHECK_PROMPT, return_tensors="pt", truncation=True, max_length=1024
    ).to(dev)

    with torch.no_grad():
        gen = model.generate(
            input_ids=desc_ids.input_ids,
            attention_mask=desc_ids.attention_mask,
            prompt_input_ids=prompt_ids.input_ids,
            prompt_attention_mask=prompt_ids.attention_mask,
        )
    log("Generation done.")
    audio = gen.cpu().numpy().squeeze()
    sr = getattr(model.config, "sampling_rate", 24000)

    log("Audio shape: " + str(audio.shape))
    log("Audio length (samples): " + str(audio.size))
    log("Sample rate: " + str(sr))
    log("Duration (s): " + str(round(audio.size / sr, 3)))
    log("")

    OUTPUT_WAV.parent.mkdir(parents=True, exist_ok=True)
    import numpy as np
    import soundfile as sf

    audio_flat = np.atleast_1d(audio).flatten().astype(np.float64)
    audio_flat = np.clip(audio_flat, -1.0, 1.0).astype(np.float32)
    sf.write(str(OUTPUT_WAV), audio_flat, sr)
    size = OUTPUT_WAV.stat().st_size
    log("Output file: " + str(OUTPUT_WAV))
    log("File size (bytes): " + str(size))
    log("=" * 60)
    log("Done. Play the WAV to confirm speech (not a tone).")


if __name__ == "__main__":
    main()
