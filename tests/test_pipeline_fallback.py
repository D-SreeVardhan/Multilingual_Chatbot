"""Test pipeline with fallback mode (no real models required)."""

from __future__ import annotations

import socket
import tempfile
from pathlib import Path

import pytest


def _ollama_reachable(timeout: float = 1.0) -> bool:
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.settimeout(timeout)
        s.connect(("127.0.0.1", 11434))
        s.close()
        return True
    except (OSError, socket.error):
        return False


@pytest.mark.slow
def test_run_pipeline_allow_fallback() -> None:
    """Run pipeline with text input so no ffmpeg/ASR needed; validates full pipeline and output shape.
    Skipped when Ollama is not running to avoid a very long HF fallback download."""
    if not _ollama_reachable():
        pytest.skip("Ollama not running at 127.0.0.1:11434; pipeline test would be very slow (HF fallback)")
    from src.pipeline.run_inference import run_pipeline

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
        out_wav = f.name
    try:
        result = run_pipeline(
            input_text="What is the capital of India?",
            pipeline_config_path="configs/pipeline.yaml",
            output_language_override="hin_Deva",
            output_audio_path=out_wav,
            device="cpu",
            strict_real=False,
        )
        assert isinstance(result, dict)
        assert "asr_text" in result
        assert "detected_language" in result
        assert "question_english" in result
        assert "answer_english" in result
        assert "answer_target_language" in result
        assert "output_audio_path" in result
        out = result["output_audio_path"]
        assert out
        assert Path(out).exists(), "output WAV should exist"
    finally:
        Path(out_wav).unlink(missing_ok=True)
