from __future__ import annotations

import re
import logging
from pathlib import Path

logger = logging.getLogger(__name__)

# Sentence-end chars for Indic (Devanagari danda) and Latin.
_SENTENCE_END_RE = re.compile(r"(?<=[।.!?])\s+|\n+")
# Max chars per TTS chunk; smaller = faster per-chunk generation on CPU.
_PARLER_CHUNK_MAX_CHARS = 200
# Max chunks to avoid very long runs (rest of text dropped for audio).
_PARLER_MAX_CHUNKS = 8


class TTSUnavailableError(RuntimeError):
    """Raised when no TTS backend could produce speech (no placeholder tone written)."""


# Target format for reply WAV so browsers and players handle it reliably.
TARGET_SAMPLE_RATE = 16000
TARGET_CHANNELS = 1

# AI4Bharat Indic Parler-TTS: one model for 21 Indic + English; better quality than MMS.
# Install: pip install git+https://github.com/huggingface/parler-tts.git
PARLER_INDIC_MODEL_ID = "ai4bharat/indic-parler-tts-pretrained"

# Recommended speaker descriptions per language (from Indic Parler-TTS docs).
# Model auto-detects language from text; description controls voice/speaker.
PARLER_LANG_DESCRIPTIONS: dict[str, str] = {
    "hin_Deva": "Rohit's voice is clear and neutral with a moderate pace. The recording is of very high quality with no background noise.",
    "kan_Knda": "Suresh's voice is clear and neutral with a moderate pace. The recording is of very high quality with no background noise.",
    "tel_Telu": "Prakash's voice is clear and neutral with a moderate pace. The recording is of very high quality with no background noise.",
    "tam_Taml": "Jaya's voice is clear and neutral with a moderate pace. The recording is of very high quality with no background noise.",
    "eng_Latn": "Mary's voice is clear and neutral with a moderate pace. The recording is of very high quality with no background noise.",
}


def _normalize_wav_to_16k_mono(wav_path: Path) -> None:
    """Rewrite WAV to 16 kHz mono 16-bit PCM in place. No-op if already in that format."""
    try:
        import soundfile as sf
        import numpy as np
    except ImportError as e:
        logger.warning(
            "TTS normalization skipped: soundfile not available (%s). Output may be 24 kHz float.",
            e,
        )
        return
    try:
        data, sr = sf.read(str(wav_path), always_2d=False)
    except Exception as e:
        logger.warning(
            "TTS normalization skipped: could not read WAV %s (%s).",
            wav_path,
            e,
        )
        return
    if data.size == 0:
        logger.warning(
            "TTS normalization skipped: empty audio in %s.",
            wav_path,
        )
        return
    if data.ndim == 2:
        data = data.mean(axis=1)
    if data.dtype == np.int16:
        data = data.astype(np.float32) / 32768.0
    elif data.dtype != np.float32:
        data = data.astype(np.float32)
    if sr != TARGET_SAMPLE_RATE:
        try:
            import torch
            import torchaudio.functional as F
            tensor = torch.from_numpy(data).float().unsqueeze(0)
            tensor = F.resample(tensor, sr, TARGET_SAMPLE_RATE)
            data = tensor.squeeze(0).numpy()
        except Exception as e:
            logger.warning(
                "TTS normalization skipped: resample failed for %s (%s). Output remains %s Hz.",
                wav_path,
                e,
                sr,
            )
            return
    data = (np.clip(data, -1.0, 1.0) * 32767).astype(np.int16)
    try:
        sf.write(str(wav_path), data, TARGET_SAMPLE_RATE, subtype="PCM_16")
    except Exception as e:
        logger.warning(
            "TTS normalization failed to write %s (%s).",
            wav_path,
            e,
        )


# Cache for Indic Parler-TTS (model_id, device) -> (model, tokenizer, description_tokenizer)
_parler_indic_cache: dict[tuple[str, str], tuple] = {}


def _get_parler_indic_model(model_id: str, device: str):
    """Load and cache Indic Parler-TTS model and tokenizers."""
    import torch
    from parler_tts import ParlerTTSForConditionalGeneration
    from transformers import AutoTokenizer

    dev = "cuda" if device == "cuda" and torch.cuda.is_available() else "cpu"
    key = (model_id, dev)
    if key in _parler_indic_cache:
        return _parler_indic_cache[key]
    model = ParlerTTSForConditionalGeneration.from_pretrained(model_id).to(dev)
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    # Description must use the text_encoder tokenizer (README: model.config.text_encoder._name_or_path).
    text_encoder = getattr(model.config, "text_encoder", None)
    desc_encoder_name = getattr(text_encoder, "_name_or_path", None) if text_encoder is not None else None
    if not desc_encoder_name:
        logger.warning(
            "Indic Parler-TTS: model.config.text_encoder._name_or_path not found; "
            "using main model tokenizer for description. Quality may be degraded (e.g. tone instead of speech)."
        )
        desc_encoder_name = model_id
    else:
        logger.debug(
            "Indic Parler-TTS description tokenizer: %s",
            desc_encoder_name,
        )
    description_tokenizer = AutoTokenizer.from_pretrained(desc_encoder_name)
    _parler_indic_cache[key] = (model, tokenizer, description_tokenizer)
    return _parler_indic_cache[key]


def _split_text_for_parler(text: str, max_chars: int = _PARLER_CHUNK_MAX_CHARS) -> list[str]:
    """Split text into chunks at sentence boundaries, each at most max_chars. Avoids cut-off ends."""
    text = (text or "").strip()
    if not text:
        return []
    if len(text) <= max_chars:
        return [text]
    parts = [s.strip() for s in _SENTENCE_END_RE.split(text) if s.strip()]
    if not parts:
        return [text[:max_chars]] if text else []
    chunks: list[str] = []
    current: list[str] = []
    current_len = 0
    for p in parts:
        need = len(p) + (1 if current else 0)
        if current_len + need > max_chars and current:
            chunks.append(" ".join(current))
            current = []
            current_len = 0
        current.append(p)
        current_len += need
    if current:
        chunks.append(" ".join(current))
    return chunks


def _synthesize_parler_indic(
    text: str,
    output_path: Path,
    language_code: str,
    model_id: str,
    device: str,
) -> bool:
    """Synthesize with AI4Bharat Indic Parler-TTS. Returns True if successful."""
    if not text or not text.strip():
        return False
    description = PARLER_LANG_DESCRIPTIONS.get(
        language_code,
        PARLER_LANG_DESCRIPTIONS.get("hin_Deva", ""),
    )
    if not description:
        return False
    try:
        import torch
        import numpy as np
        import soundfile as sf

        model, tokenizer, description_tokenizer = _get_parler_indic_model(
            model_id, device
        )
        dev = next(model.parameters()).device
        sr = getattr(model.config, "sampling_rate", 24000)
        min_samples = int(0.1 * sr)

        desc_ids = description_tokenizer(
            description, return_tensors="pt", truncation=True, max_length=512, return_attention_mask=True
        ).to(dev)
        desc_attn = getattr(desc_ids, "attention_mask", None)
        if desc_attn is None:
            desc_attn = torch.ones_like(desc_ids.input_ids, dtype=torch.long, device=dev)
        else:
            desc_attn = desc_ids.attention_mask

        chunks = _split_text_for_parler(text)[: _PARLER_MAX_CHUNKS]
        audios: list[np.ndarray] = []
        silence_gap = int(0.08 * sr)  # 80 ms between chunks
        silence = np.zeros(silence_gap, dtype=np.float32)

        for i, chunk in enumerate(chunks):
            if not chunk.strip():
                continue
            prompt_ids = tokenizer(
                chunk, return_tensors="pt", truncation=True, max_length=512, return_attention_mask=True
            ).to(dev)
            prompt_attn = getattr(prompt_ids, "attention_mask", None)
            if prompt_attn is None:
                prompt_attn = torch.ones_like(prompt_ids.input_ids, dtype=torch.long, device=dev)
            with torch.no_grad():
                gen = model.generate(
                    input_ids=desc_ids.input_ids,
                    attention_mask=desc_attn,
                    prompt_input_ids=prompt_ids.input_ids,
                    prompt_attention_mask=prompt_attn,
                )
            audio = gen.cpu().numpy().squeeze()
            audio = np.atleast_1d(audio).flatten().astype(np.float64)
            if audio.size < min_samples:
                logger.warning(
                    "Indic Parler-TTS chunk %d too short: %d samples; skipping.",
                    i + 1,
                    audio.size,
                )
                continue
            audio = np.clip(audio, -1.0, 1.0).astype(np.float32)
            audios.append(audio)
            if i < len(chunks) - 1:
                audios.append(silence)

        if not audios:
            logger.warning("Indic Parler-TTS produced no valid audio chunks.")
            return False
        combined = np.concatenate(audios)
        sf.write(str(output_path), combined, sr)
        return output_path.exists() and output_path.stat().st_size > 0
    except Exception as e:
        logger.warning("Indic Parler-TTS synthesis failed: %s", e)
        return False


# Special model name: use system TTS (pyttsx3) only, no Coqui/Indic Parler.
SYSTEM_TTS_MODEL_ID = "pyttsx3"


class SpeechSynthesizer:
    def __init__(self, model_name: str, device: str = "cpu") -> None:
        self.tts = None
        self.model_name = model_name
        self.device = device
        self._use_parler_indic = model_name.strip() == PARLER_INDIC_MODEL_ID
        self._use_system_tts_only = model_name.strip().lower() in (
            SYSTEM_TTS_MODEL_ID,
            "system",
        )

        if self._use_parler_indic:
            logger.info(
                "TTS backend: AI4Bharat Indic Parler-TTS (model loaded on first synthesis)"
            )
            return
        if self._use_system_tts_only:
            logger.info("TTS backend: system (pyttsx3) only")
            return

        try:
            from TTS.api import TTS

            self.tts = TTS(
                model_name,
                progress_bar=True,
                gpu=(device == "cuda"),
            ).to(device)
            logger.info("TTS loaded (Coqui): %s on %s", model_name, device)
        except Exception as e:
            logger.warning("TTS failed to load %s: %s. Fallbacks may be used.", model_name, e)
            self.tts = None

    def synthesize_to_file(
        self,
        text: str,
        output_wav: str,
        language_code: str | None = None,
    ) -> str:
        path_obj = Path(output_wav)
        path_obj.parent.mkdir(parents=True, exist_ok=True)

        if self._use_parler_indic:
            lang = language_code or "hin_Deva"
            if _synthesize_parler_indic(
                text, path_obj, lang, PARLER_INDIC_MODEL_ID, self.device
            ):
                if path_obj.exists() and path_obj.stat().st_size > 0:
                    _normalize_wav_to_16k_mono(path_obj)
                return str(path_obj)

        if self._use_system_tts_only:
            # Skip Coqui, go straight to pyttsx3.
            pass
        elif self.tts is not None:
            try:
                self.tts.tts_to_file(text=text, file_path=str(path_obj))
                if path_obj.exists() and path_obj.stat().st_size > 0:
                    _normalize_wav_to_16k_mono(path_obj)
                    return str(path_obj)
            except Exception as e:
                logger.warning("Coqui TTS synthesize_to_file failed: %s", e)

        try:
            import pyttsx3

            engine = pyttsx3.init()
            # Prefer a system voice that matches the requested language (e.g. Hindi for hin_Deva).
            if language_code:
                _voice_keywords = {
                    "hin_Deva": ("hi", "hindi", "hin"),
                    "kan_Knda": ("kn", "kannada", "kan"),
                    "tel_Telu": ("te", "telugu", "tel"),
                    "tam_Taml": ("ta", "tamil", "tam"),
                }
                keywords = _voice_keywords.get(language_code.strip())
                if keywords:
                    try:
                        voices = engine.getProperty("voices")
                        for v in voices:
                            vid = (getattr(v, "id", "") or "").lower()
                            vname = (getattr(v, "name", "") or "").lower()
                            if any(kw in vid or kw in vname for kw in keywords):
                                engine.setProperty("voice", v.id)
                                break
                    except Exception:
                        pass
            engine.save_to_file(text, str(path_obj))
            engine.runAndWait()
            if path_obj.exists() and path_obj.stat().st_size > 0:
                _normalize_wav_to_16k_mono(path_obj)
                return str(path_obj)
        except Exception as e:
            logger.debug("pyttsx3 TTS failed: %s", e)

        # Fallback: only use Coqui English when the requested language is English. Never speak Indic
        # text with the English model (wrong pronunciation). For Indic, leave TTS unavailable.
        _indic_codes = ("hin_Deva", "kan_Knda", "tel_Telu", "tam_Taml")
        if self._use_system_tts_only and (language_code or "").strip() not in _indic_codes:
            try:
                from TTS.api import TTS
                fallback = TTS("tts_models/en/ljspeech/vits", progress_bar=False, gpu=(self.device == "cuda")).to(self.device)
                fallback.tts_to_file(text=text, file_path=str(path_obj))
                if path_obj.exists() and path_obj.stat().st_size > 0:
                    _normalize_wav_to_16k_mono(path_obj)
                    return str(path_obj)
            except Exception as e:
                logger.debug("Coqui English fallback for system TTS failed: %s", e)

        raise TTSUnavailableError(
            "No TTS produced speech. Install TTS or parler-tts, ensure models are downloaded "
            f"(model: {self.model_name}), and check internet if models are not cached."
        )
