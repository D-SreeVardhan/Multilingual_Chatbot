from __future__ import annotations

import threading
from pathlib import Path
import sys
from typing import Any, Callable

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import logging

from src.asr.transcribe import ASRTranscriber
from src.llm.answer import OpenDomainLLM
from src.mt.translate import BilingualMT
from src.tts.speak import SpeechSynthesizer, TTSUnavailableError
from src.utils.config import load_yaml
from src.utils.paths import resolve_path

logger = logging.getLogger(__name__)

# Cache for pipeline components: (pipeline_config_path, device) -> components dict.
# Used to avoid reloading models on repeated run_pipeline() calls.
_pipeline_cache: dict[tuple[str, str], dict[str, Any]] = {}


# All supported Indic/English languages: (NLLB/FLORES code, ISO 639-1 for ASR).
# Keep in sync with app.SUPPORTED_LANGS so "I'm speaking in" hint works for every option.
_NLLB_TO_ISO = (
    ("hin_Deva", "hi"),   # Hindi
    ("eng_Latn", "en"),   # English
    ("tam_Taml", "ta"),   # Tamil
    ("tel_Telu", "te"),   # Telugu
    ("kan_Knda", "kn"),   # Kannada
)
# Only these languages are considered; avoids Chinese/Japanese/etc. from ASR or langid.
_ALLOWED_ISO = {iso for _, iso in _NLLB_TO_ISO}


def _langid_to_nllb(lang: str) -> str:
    iso_to_nllb = {iso: nllb for nllb, iso in _NLLB_TO_ISO}
    return iso_to_nllb.get(lang, "eng_Latn")


def _nllb_to_iso6391(code: str) -> str | None:
    """Map NLLB/FLORES code to ISO 639-1 for Whisper ASR (e.g. tel_Telu -> te)."""
    if not code or code == "auto":
        return None
    nllb_to_iso = {nllb: iso for nllb, iso in _NLLB_TO_ISO}
    return nllb_to_iso.get(code)


def _normalize_lang_code(lang: str | None) -> str | None:
    if not lang:
        return None
    l = lang.lower().strip()
    if l.startswith("__label__"):
        l = l.replace("__label__", "", 1)
    if "_" in l:
        l = l.split("_", 1)[0]
    if "-" in l:
        l = l.split("-", 1)[0]
    return l or None


def _huggingface_reachable(timeout: float = 8.0) -> bool:
    """Return True if Hugging Face can be reached. Avoids long retry spam when offline."""
    import os
    if os.environ.get("TRANSFORMERS_OFFLINE") == "1" or os.environ.get("HF_HUB_OFFLINE") == "1":
        return True  # User chose offline; let library use cache only
    for attempt in range(2):
        try:
            import urllib.request
            urllib.request.urlopen("https://huggingface.co", timeout=timeout)
            return True
        except Exception:
            if attempt == 0:
                timeout = min(timeout + 3.0, 15.0)
    return False


def run_pipeline(
    audio_path: str | None = None,
    input_text: str | None = None,
    raw_audio: tuple | None = None,
    pipeline_config_path: str = "configs/pipeline.yaml",
    output_language_override: str | None = None,
    input_language_hint: str | None = None,
    output_audio_path: str | None = None,
    device: str = "cpu",
    strict_real: bool = False,
    step_callback: Callable[[str, dict], None] | None = None,
) -> dict[str, Any]:
    cache_key = (pipeline_config_path, device)
    if cache_key not in _pipeline_cache:
        if not _huggingface_reachable():
            logger.warning(
                "Hugging Face is unreachable. Attempting to load pipeline using cached models. "
                "If models are missing, set TRANSFORMERS_OFFLINE=1 after pre-downloading, or check your connection."
            )
        pconf = load_yaml(pipeline_config_path)
        asr_conf = load_yaml(pconf["asr_config"])
        mt_conf = load_yaml(pconf["mt_config"])
        llm_conf = load_yaml(pconf["llm_config"])
        tts_conf = load_yaml(pconf["tts_config"])

        asr_runtime_model = asr_conf.get("runtime_model", "small")
        asr_ckpt = resolve_path(asr_conf.get("output_dir", ""))
        if asr_ckpt.exists():
            # Only use checkpoint path if root dir has actual model weight files (not training checkpoints)
            has_weights = (
                (asr_ckpt / "model.safetensors").exists()
                or (asr_ckpt / "pytorch_model.bin").exists()
            )
            if not has_weights:
                asr_runtime_model = asr_conf.get("runtime_model", "tiny")
                logger.info("ASR checkpoint dir has no weights, using runtime_model %s", asr_runtime_model)
            else:
                asr_runtime_model = str(asr_ckpt)

        logger.info("ASR model: %s", asr_runtime_model)
        asr = ASRTranscriber(model_size_or_path=asr_runtime_model, device=device)
        mt = BilingualMT(mt_conf["model_name"], device=device)
        llm = OpenDomainLLM(
            ollama_url=llm_conf.get("ollama_url", "http://127.0.0.1:11434"),
            ollama_model=llm_conf.get("ollama_model", "llama3.2"),
            ollama_timeout_seconds=int(llm_conf.get("ollama_timeout_seconds", 120)),
            ollama_num_predict=int(llm_conf.get("ollama_num_predict", 512)),
            hf_fallback_model=llm_conf.get("hf_fallback_model", "Qwen/Qwen2-0.5B-Instruct"),
            hf_max_new_tokens=int(llm_conf.get("hf_max_new_tokens", 512)),
            hf_temperature=float(llm_conf.get("hf_temperature", 0.3)),
            device=device,
        )
        _pipeline_cache[cache_key] = {
            "pconf": pconf,
            "asr_conf": asr_conf,
            "asr": asr,
            "mt": mt,
            "llm": llm,
            "tts_conf": tts_conf,
        }

    comp = _pipeline_cache[cache_key]
    pconf = comp["pconf"]
    asr_conf = comp["asr_conf"]
    asr = comp["asr"]
    mt = comp["mt"]
    llm = comp["llm"]
    tts_conf = comp["tts_conf"]

    use_text_input = bool(input_text and str(input_text).strip())
    if use_text_input:
        class _TextInputResult:
            text: str
            language: str | None
        asr_result = _TextInputResult()
        asr_result.text = str(input_text).strip()
        asr_result.language = None
    else:
        if not audio_path and not raw_audio:
            raise ValueError("Provide either audio_path, raw_audio, or input_text")
        if strict_real and getattr(asr, "model", None) is None:
            raise RuntimeError(
                "ASR runtime is in fallback mode (faster-whisper unavailable). "
                "Install real ASR dependencies first."
            )
        asr_lang = asr_conf.get("language")
        hint_iso = _nllb_to_iso6391(input_language_hint) if input_language_hint else None
        if hint_iso:
            asr_lang = hint_iso
            logger.info("Pipeline: using input_language_hint %s -> ASR language=%s", input_language_hint, asr_lang)
        if raw_audio is not None:
            import numpy as np
            arr, sr = raw_audio
            if not isinstance(arr, np.ndarray):
                arr = np.array(arr, dtype=np.float32)
            asr_result = asr.transcribe(
                audio_path or "",
                language=asr_lang,
                audio_array=arr,
                sampling_rate=int(sr),
            )
        else:
            asr_result = asr.transcribe(str(resolve_path(audio_path)), language=asr_lang)

    # Use fixed default source language (no input language detection).
    default_src = pconf.get("default_src_lang", "eng_Latn")
    if input_language_hint and _nllb_to_iso6391(input_language_hint):
        src_lang = input_language_hint
        detected_lang_norm = _nllb_to_iso6391(input_language_hint)
    else:
        src_lang = default_src
        detected_lang_norm = _nllb_to_iso6391(default_src) or "en"
    lang_prob = 1.0

    if step_callback:
        step_callback("transcript", {"asr_text": asr_result.text, "detected_language": detected_lang_norm})

    if strict_real and (getattr(mt, "model", None) is None or getattr(mt, "tokenizer", None) is None):
        raise RuntimeError(
            "Translation runtime is in fallback mode (transformers model/tokenizer unavailable)."
        )
    question_en = mt.to_english(asr_result.text, src_lang)
    if step_callback:
        step_callback("question_english", {"question_english": question_en})

    if step_callback:
        def on_delta(delta: str) -> None:
            step_callback("answer_english_stream", {"delta": delta})
        answer_en = llm.answer_stream(question_en, on_delta)
        step_callback("answer_english", {"answer_english": answer_en})
    else:
        answer_en = llm.answer(question_en)

    target_lang = output_language_override or pconf.get("output_language", "hin_Deva")
    answer_target = mt.from_english(answer_en, target_lang)
    if step_callback:
        step_callback("answer_translated", {"answer_target_language": answer_target, "target_language_code": target_lang})

    tts_model = (tts_conf.get("model_by_lang") or {}).get(target_lang) or tts_conf.get("model_name", "facebook/mms-tts-hin")
    tts = SpeechSynthesizer(tts_model, device=device)
    if strict_real and getattr(tts, "tts", None) is None:
        raise RuntimeError(
            "TTS runtime is in fallback mode (Coqui TTS unavailable). "
            "Install TTS or disable strict mode explicitly."
        )
    output_wav = output_audio_path
    if not output_wav:
        output_wav = str(resolve_path(Path("artifacts") / "outputs" / "reply.wav"))
    Path(output_wav).parent.mkdir(parents=True, exist_ok=True)
    tts_unavailable = False
    tts_error_message = None

    tts_result: dict[str, Any] = {"done": False, "path": None, "error": None}

    def _run_tts() -> None:
        try:
            tts.synthesize_to_file(answer_target, output_wav, language_code=target_lang)
            tts_result["done"] = True
            tts_result["path"] = output_wav
        except TTSUnavailableError as e:
            tts_result["error"] = str(e)
        except Exception as e:
            tts_result["error"] = str(e)

    tts_thread = threading.Thread(target=_run_tts, daemon=True)
    tts_thread.start()
    tts_thread.join()  # Wait for TTS to finish (no timeout)
    if not tts_result["done"]:
        tts_unavailable = True
        if tts_result["error"]:
            tts_error_message = tts_result["error"]
        output_wav = None
    elif tts_result["error"]:
        tts_unavailable = True
        tts_error_message = tts_result["error"]
        output_wav = None

    out = {
        "asr_text": asr_result.text,
        "detected_language": detected_lang_norm,
        "language_confidence": lang_prob,
        "question_english": question_en,
        "answer_english": answer_en,
        "target_language_code": target_lang,
        "answer_target_language": answer_target,
        "output_audio_path": output_wav,
        "tts_unavailable": tts_unavailable,
        "tts_error": tts_error_message,
    }
    if step_callback:
        step_callback("done", out)
    return out
