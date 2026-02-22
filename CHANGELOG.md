# Changelog

All notable changes to the NLP Voice Doubt Solver project are documented here.

---

## [Unreleased] – 2026-02-22

### Added

- **Indic Parler-TTS pre-download script**  
  `scripts/download_indic_parler_tts.py` downloads the Indic Parler-TTS model and description tokenizer (e.g. `google/flan-t5-large`) to the Hugging Face cache so the app does not need to download on first request. Run once: `python3 scripts/download_indic_parler_tts.py`.

- **TTS diagnostic scripts**  
  - `scripts/check_tts.py` — single synthesis with Indic Parler-TTS; prints tokenizer source, audio shape, sample rate, file size.  
  - `scripts/check_tts_mms.py` — Coqui TTS (e.g. `tts_models/en/ljspeech/vits`) with progress; useful to verify English TTS and espeak-ng.

- **Sentence-based chunking for long TTS**  
  Long answers are split at sentence boundaries (Devanagari `।` and Latin `.` `!` `?`) into chunks of up to 400 characters. Each chunk is synthesized separately and concatenated with an 80 ms pause, avoiding cut-off or garbled audio at the end.

### Changed

- **Indic TTS pronunciation**  
  - **Config:** `configs/tts.yaml` now uses **Indic Parler-TTS** (`ai4bharat/indic-parler-tts-pretrained`) for Hindi, Kannada, Telugu, and Tamil. English remains **Coqui** (`tts_models/en/ljspeech/vits`) for fast, correct English voice.  
  - **No English fallback for Indic:** When Indic Parler is unavailable or fails, the app no longer falls back to the Coqui English model for Indic text (which produced wrong pronunciation). Users see the correct translated text and “Audio unavailable” instead of mispronounced speech.  
  - **pyttsx3:** When using system TTS, the code tries to select a system voice that matches the target language (e.g. Hindi for `hin_Deva`) via `engine.getProperty('voices')` before synthesis.

- **TTS timeout removed**  
  The pipeline no longer applies a time limit to TTS. It waits until synthesis finishes (model load + generation), so the first Indic request can complete even when loading the large model on CPU.

- **Longer text supported**  
  - **TTS:** Prompt token limit for Indic Parler increased from 1024 to 2048 so more of the answer is spoken.  
  - **MT:** Translation `max_new_tokens` increased from 256 to 512 for both to-English and from-English so longer answers are translated and passed to TTS.

- **TTS normalization and validation**  
  - Description tokenizer for Indic Parler is taken from `model.config.text_encoder._name_or_path` (with warning if missing).  
  - Audio from Indic Parler is validated (1D, minimum length ~0.1 s), clipped to [-1, 1] before write, and normalization failures are logged.

### Fixed

- **Wrong Hindi/Indic pronunciation**  
  Cause: pyttsx3 often failed on macOS → fallback used Coqui **English** model to read **Hindi** text → unintelligible output. Fix: use Indic Parler-TTS for Indic languages and do not fall back to English TTS for Indic.

- **TTS “just a tone”**  
  Cause: description tokenizer could fall back to the main model tokenizer; degenerate or very short audio was still written. Fix: correct description tokenizer resolution, audio validation and clipping, and logging when normalization is skipped.

- **Words cut off in audio**  
  Cause: TTS prompt truncated at 1024 tokens and/or translation at 256 tokens; long single-prompt synthesis degraded at the end. Fix: higher token limits and sentence-chunked synthesis with concatenated audio.

- **Hugging Face unreachable (SSL)**  
  If Python’s SSL certificates were not installed (e.g. macOS), `urllib.request.urlopen("https://huggingface.co")` failed with `CERTIFICATE_VERIFY_FAILED`. Fix: run the “Install Certificates” command for the Python installation (e.g. macOS: open `Install Certificates.command` in the Python 3.11 folder).

### Documentation

- README and docs updated for Indic Parler-TTS, pre-download script, Coqui/espeak-ng for English, and current TTS behavior.  
- REQUIREMENTS.md: Indic Parler-TTS and flan-t5-large cache sizes; espeak-ng for Coqui.  
- INDIAN_LANGUAGES.md: TTS model-by-language and Indic Parler.  
- ALGORITHMS_AND_TECHNOLOGY.md: TTS section updated to Indic Parler-TTS + Coqui + pyttsx3.

---

## Earlier versions

The pipeline originally used MMS-TTS (e.g. `facebook/mms-tts-hin`) or a single Coqui model. Indic Parler-TTS and per-language TTS configuration were added to improve pronunciation and reliability for Hindi, Tamil, Telugu, and Kannada.
