from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class ASRResult:
    text: str
    language: str | None


class ASRTranscriber:
    def __init__(self, model_size_or_path: str = "small", device: str = "cpu") -> None:
        self.model: Any = None
        self.backend = "fallback"
        self.device = device
        model_path = Path(model_size_or_path)

        # Prefer a locally fine-tuned HF checkpoint when present.
        if model_path.exists():
            try:
                from transformers import pipeline

                self.model = pipeline(
                    "automatic-speech-recognition",
                    model=model_size_or_path,
                    device=0 if device == "cuda" else -1,
                )
                self.backend = "transformers"
                return
            except Exception:
                self.model = None

        try:
            from faster_whisper import WhisperModel

            self.model = WhisperModel(model_size_or_path, device=device)
            self.backend = "faster_whisper"
        except Exception:
            self.model = None
            self.backend = "fallback"

    def transcribe(self, audio_path: str, language: str | None = None) -> ASRResult:
        if self.model is None:
            stem = Path(audio_path).stem.replace("_", " ").strip() or "audio input"
            return ASRResult(text=f"Demo transcript from {stem}", language=language or "en")
        if self.backend == "transformers":
            result = self.model(audio_path)
            text = str(result.get("text", "")).strip()
            lang = result.get("language")
            return ASRResult(text=text, language=str(lang) if lang else language)

        segments, info = self.model.transcribe(audio_path, language=language)
        text = " ".join(segment.text.strip() for segment in segments).strip()
        return ASRResult(text=text, language=getattr(info, "language", None))
