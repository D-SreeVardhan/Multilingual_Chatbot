from __future__ import annotations

import logging
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

# Full language names for WhisperProcessor.get_decoder_prompt_ids (some versions expect these)
_ISO_TO_WHISPER_LANG = {
    "hi": "hindi",
    "en": "english",
    "ta": "tamil",
    "te": "telugu",
    "kn": "kannada",
}

# Whisper generate() in transformers 4.46 still uses legacy past_key_values tuple
warnings.filterwarnings(
    "ignore",
    message=".*past_key_values.*EncoderDecoderCache.*",
    category=DeprecationWarning,
    module="transformers",
)


@dataclass
class ASRResult:
    text: str
    language: str | None


def _ensure_float32_16k(audio: np.ndarray, sr: int) -> tuple[np.ndarray, int]:
    """Return (float32 mono, 16000 Hz) for ASR. Avoids loading from file (no ffmpeg)."""
    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    if audio.dtype == np.int16:
        audio = audio.astype(np.float32) / 32768.0
    elif audio.dtype != np.float32:
        audio = audio.astype(np.float32)
    if sr != 16000:
        num = int(len(audio) * 16000 / sr)
        idx = np.linspace(0, len(audio) - 1, num=num, dtype=np.float32)
        audio = np.interp(idx, np.arange(len(audio), dtype=np.float32), audio).astype(np.float32)
        sr = 16000
    return audio, sr


class ASRTranscriber:
    def __init__(self, model_size_or_path: str = "small", device: str = "cpu") -> None:
        self.model: Any = None
        self.backend = "fallback"
        self.device = device
        model_path = Path(model_size_or_path)

        # Prefer a locally fine-tuned HF Whisper checkpoint when present.
        # Use processor + model directly to avoid pipeline warnings:
        # - "inputs" deprecated → we pass input_features
        # - forced_decoder_ids vs task=transcribe conflict → we set forced_decoder_ids=None
        if model_path.exists():
            try:
                import torch
                from transformers import WhisperForConditionalGeneration, WhisperProcessor

                dev = "cuda" if device == "cuda" else "cpu"
                self._processor = WhisperProcessor.from_pretrained(model_size_or_path)
                self.model = WhisperForConditionalGeneration.from_pretrained(model_size_or_path)
                self.model.to(dev)
                self.model.generation_config.forced_decoder_ids = None  # use task=transcribe only
                self.model.generation_config.task = "transcribe"
                self._asr_device = dev
                self.backend = "transformers"
                return
            except Exception as e:
                logger.warning("ASR: local checkpoint load failed: %s", e)
                self.model = None
                self._processor = None
                self._asr_device = None

        # Try faster_whisper (use "tiny" if path was given but has no weights / not a valid model name)
        model_name = model_size_or_path
        if model_path.exists():
            model_name = "tiny"
        for attempt_name in ([model_name] if model_name == model_size_or_path else [model_size_or_path, "tiny"]):
            try:
                from faster_whisper import WhisperModel

                self.model = WhisperModel(attempt_name, device=device)
                self.backend = "faster_whisper"
                logger.info("ASR: loaded faster_whisper model %s", attempt_name)
                break
            except Exception as e:
                logger.warning("ASR: faster_whisper load failed for %s: %s", attempt_name, e)
                self.model = None
        if self.model is None:
            self.backend = "fallback"
            logger.warning("ASR: using demo fallback (no model loaded)")

    def transcribe(
        self,
        audio_path: str,
        language: str | None = None,
        audio_array: np.ndarray | None = None,
        sampling_rate: int | None = None,
    ) -> ASRResult:
        if self.model is None:
            stem = Path(audio_path).stem.replace("_", " ").strip() if audio_path else "audio input"
            return ASRResult(text=f"Demo transcript from {stem}", language=language or "en")
        if audio_array is not None and sampling_rate is not None:
            audio_array, sampling_rate = _ensure_float32_16k(audio_array, sampling_rate)
        if self.backend == "transformers":
            proc = self._processor
            dev = self._asr_device
            if audio_array is not None:
                arr, sr = audio_array, sampling_rate
            else:
                try:
                    import soundfile as sf
                    arr, sr = sf.read(audio_path, dtype="float32")
                except Exception:
                    # Fallback: let processor load (may use ffmpeg)
                    arr, sr = None, None
                if arr is None:
                    # Last resort: return demo result if file can't be read
                    stem = Path(audio_path).stem.replace("_", " ").strip()
                    return ASRResult(text=f"Demo transcript from {stem}", language=language or "en")
                arr, sr = _ensure_float32_16k(arr, sr)
            import torch
            features = proc(arr, sampling_rate=sr, return_tensors="pt").input_features.to(dev)
            gen = self.model.generate(input_features=features, generation_config=self.model.generation_config)
            text = proc.batch_decode(gen, skip_special_tokens=True)[0].strip()
            return ASRResult(text=text, language=language)
        if self.backend == "faster_whisper":
            if language:
                logger.info("ASR (faster_whisper): forcing language=%s", language)
            if audio_array is not None:
                segments, info = self.model.transcribe(audio_array, language=language)
            else:
                segments, info = self.model.transcribe(audio_path, language=language)
            text = " ".join(segment.text.strip() for segment in segments).strip()
            return ASRResult(text=text, language=getattr(info, "language", None))
        stem = Path(audio_path).stem.replace("_", " ").strip() if audio_path else "audio"
        return ASRResult(text=f"Demo transcript from {stem}", language=language or "en")
