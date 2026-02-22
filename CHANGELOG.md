# Changelog

All notable changes to the NLP Voice Doubt Solver project are documented here.

---

## [Unreleased] – 2026-02-22

### Added

- **Streaming pipeline and live UI**  
  - **Server-Sent Events (SSE):** New endpoint `POST /api/run_stream` streams pipeline steps so the UI can show progress as each step completes. Events: `transcript` → `question_english` → `answer_english_stream` (deltas) → `answer_english` → `done`.  
  - **GPT-style answer streaming:** The English answer streams token-by-token (Ollama) or token-by-token (HF fallback via `TextIteratorStreamer`). The UI appends each delta to the “Answer (English)” section with a blinking cursor until the full answer is received.  
  - **Stop button:** A “Stop” button appears while a request is in progress; clicking it aborts the stream (client-side `AbortController`) so the user can cancel and keep partial results.

- **LLM streaming**  
  - **Ollama:** When using the stream API, the app uses `stream: true` and reads NDJSON from `/api/generate`, pushing each `response` chunk as a delta.  
  - **Hugging Face fallback:** `answer_stream()` uses `TextIteratorStreamer` so tokens are streamed as they are generated; the full reply is still returned for translation and TTS.

- **LLM factuality improvements**  
  - **System prompt:** Added explicit instructions to be factual, not invent names/dates/relationships, and to say “I’m not sure” when uncertain.  
  - **HF fallback model:** Switched from `Qwen/Qwen2-0.5B-Instruct` to **Qwen/Qwen2-1.5B-Instruct** for more accurate factual answers.  
  - **Temperature:** HF fallback temperature lowered to **0.1** (and capped at 0.2 in code) to reduce hallucination.  
  - **HF model caching:** The Hugging Face model and tokenizer are loaded once on first fallback use and reused for later requests.

- **MT repetition and quality**  
  - **Anti-repetition:** NLLB generation now uses `repetition_penalty=1.2`, `length_penalty=0.6`, `no_repeat_ngram_size=4`, and `early_stopping=True` to prevent runaway repetition (e.g. repeated “ಗಿಟಾರ್” in Kannada or “ది వేర్ వేర్” in Telugu).  
  - **Source truncation:** Tokenizer `max_length=1024` for translation inputs so long paragraphs don’t overload the model.

- **ASR fallback and logging**  
  - When the pipeline points to a checkpoint directory that has no model weights, the runtime model name (e.g. `tiny`) is used so **faster-whisper** loads correctly instead of staying in demo mode.  
  - If the local checkpoint path is given but loading fails, the transcriber tries **faster-whisper** with `"tiny"` as a second attempt.  
  - INFO/WARNING logging added for ASR model choice and load failures so “demo transcript” causes is visible in the terminal.

- **LLM test script**  
  - `scripts/test_llm_answer.py` runs a single Guns N’ Roses question through the LLM (Ollama or HF fallback) and reports whether the answer contains known hallucinations (e.g. Tom Hanks/Joe Biden) or real members (Axl/Slash).

### Changed

- **Web UI uses streaming by default**  
  - Form submit calls `/api/run_stream` instead of `/api/run`. Transcript, Question (English), and Answer (English) appear as soon as each step completes; the answer streams in live. Translated answer and audio appear when the pipeline sends `done`.

- **Stream timeout**  
  - Timeout for waiting on the next pipeline event increased from 5 minutes to **15 minutes** so the first request (HF LLM load + inference + TTS) can complete without “Pipeline timed out”.

- **ASR checkpoint logic**  
  - The pipeline uses the checkpoint path for ASR only if the **root** of that directory contains `model.safetensors` or `pytorch_model.bin`. Training subdirs (e.g. `checkpoint-79`) are no longer treated as having weights, so the app correctly falls back to the configured runtime model (e.g. `tiny`).

- **Indic Parler-TTS**  
  - Explicit `attention_mask` and `prompt_attention_mask` are passed to `model.generate()` (with `return_attention_mask=True` and fallback to `ones_like` when missing) to avoid the “full attention mask” path that caused very slow or stuck generation.  
  - Chunk size reduced to **200** characters and **max 8 chunks**; prompt tokenizer `max_length` set to **512** for faster per-chunk generation on CPU.

- **Flask stream and URL**  
  - The stream generator no longer calls `url_for()` when building the `done` payload (which raised “Working outside of application context”). The audio URL is built as `"/outputs/" + filename`.

- **App logging**  
  - `logging.basicConfig(level=logging.INFO)` added in `app.py` so ASR and pipeline log messages appear in the terminal.

### Fixed

- **“Demo transcript” when faster-whisper was installed**  
  - Cause: The pipeline used `artifacts/checkpoints/asr` as the ASR model path when that directory existed; it contains only config/tokenizer (no weight files). The HF loader failed, then faster-whisper was called with that path (it expects a model name like `tiny`), so both failed and the app fell back to demo.  
  - Fix: Use the checkpoint path only when it has weight files in the root; otherwise use `runtime_model` (e.g. `tiny`). The transcriber also tries `"tiny"` when given a path and the path load fails.

- **Wrong LLM answers (e.g. Guns N’ Roses with Tom Hanks/Joe Biden)**  
  - Cause: Small HF fallback (0.5B) and no anti-hallucination instructions.  
  - Fix: Stronger system prompt, 1.5B fallback model, lower temperature, and optional test script to verify answers.

- **MT repetition and garbled endings (Telugu/Kannada)**  
  - Cause: NLLB generation had no repetition penalty or length penalty.  
  - Fix: `repetition_penalty`, `length_penalty`, `no_repeat_ngram_size`, and `early_stopping` in `src/mt/translate.py`.

- **Pipeline timed out on first request**  
  - Cause: First request loads HF LLM (1.5B) and TTS; 5-minute stream timeout was too short.  
  - Fix: Stream timeout increased to 15 minutes.

- **Network error / “Working outside of application context”**  
  - Cause: `url_for("serve_output", ...)` was called inside the stream generator, which runs outside Flask’s app context.  
  - Fix: Build the audio URL as the literal path `"/outputs/" + filename` in the generator.

### Documentation

- CHANGELOG: this section documents streaming, stop button, ASR/LLM/MT/TTS fixes, and script additions.  
- README: updated to mention streaming UI, stop button, faster-whisper for real transcription, and LLM fallback.  
- docs/RUNBOOK.md: note on streaming and first-request duration.  
- docs/REQUIREMENTS.md: mention `python3 -m pip` for installs and optional test script.

---

### Added (earlier in 2026-02-22)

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
