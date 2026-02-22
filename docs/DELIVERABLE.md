# Deliverable state

## What’s included

- **Web UI:** Run `python app.py` and open http://127.0.0.1:5050. Record voice, upload a WAV, or paste text; choose reply language (Hindi, Tamil, Telugu, Kannada, English). Results stream live (transcript → question → answer token-by-token → translated answer + audio). **Stop** button cancels the request.
- **CLI demo:** `python scripts/09_run_demo.py --no-mic --audio data/raw/asr/sample1.wav --allow-fallback`
- **Pipeline:** ASR → language ID → MT to English → QA (retrieve + read) → MT to target language → TTS. Works in **fallback mode** without full model installs (placeholder transcript/answer and tone audio).
- **Data:** Use `scripts/01_download_data.py` and `scripts/02_prepare_data.py` to populate `data/`. Existing splits under `data/splits/` and `data/processed/` are used if present.
- **Training:** Run `scripts/03_train_asr.py`, `04_train_mt.py`, `05_train_qa_retriever.py`, `06_train_qa_reader.py` (each with `--epochs 1` or more). Requires install of `requirements.txt` (PyTorch, transformers, etc.). Training is optional; the UI and CLI work with pretrained/fallback models.

## Quick run (no training)

1. `pip install -r requirements.txt` (or at least: flask PyYAML)
2. `python app.py`
3. Open http://127.0.0.1:5050 and upload a 16 kHz WAV file.

First request may be slow if models are downloaded on the fly. For best Indic voice quality, run once: `python3 scripts/download_indic_parler_tts.py` to pre-download the TTS model (~3.75 GB). No TTS timeout—the app waits until synthesis finishes.

## Port

The web app uses **port 5050** (5000 is often used by AirPlay on macOS). Change the port in `app.py` if needed.
