# Hardware and Software Requirements

This document specifies the hardware and software requirements for the **NLP Voice Doubt Solver** project (Indian languages: Hindi, Tamil, Telugu, Kannada). All numbers are guidance; actual usage depends on dataset sizes and batch settings.

---

## Software Requirements

### Python
| Requirement | Version |
|-------------|---------|
| **Python** | **≥ 3.10** (see `pyproject.toml` `requires-python`) |

### Operating system
- **Supported:** Windows 10/11, macOS 10.15+, Linux (e.g. Ubuntu 20.04+).
- **Note:** The demo’s “play audio” feature uses Windows-only APIs (`winsound`, `os.startfile`). On macOS/Linux, use `--no-play` and play the output WAV with a local player.

### Core dependencies (from `pyproject.toml`)

| Package | Minimum version | Purpose |
|---------|-----------------|---------|
| PyYAML | 6.0.2 | Config files (`configs/*.yaml`) |
| python-dotenv | 1.0.1 | Environment variables |
| datasets | 2.20.0 | Data download (script 01) and training (03–06) |
| evaluate | 0.4.2 | Evaluation utilities |
| transformers | 4.43.0 | ASR (HF pipeline), MT (NLLB), QA reader |
| accelerate | 0.33.0 | Distributed / mixed-precision training |
| sentence-transformers | 3.0.1 | QA retriever embeddings |
| faiss-cpu | 1.8.0.post1 | QA retriever vector index (use `faiss-gpu` for GPU index) |
| torch | 2.3.1 | All model inference and training |
| torchaudio | 2.3.1 | ASR training (audio I/O) |
| soundfile | 0.12.1 | ASR training (read/write WAV) |
| faster-whisper | 1.0.3 | ASR inference (preferred backend) |
| TTS | 0.22.0 | Coqui TTS (fallback when Indic Parler-TTS not used) |
| fasttext-wheel | 0.9.2 | Language detection (fastText) |
| sacrebleu | 2.4.3 | MT evaluation (BLEU) |
| jiwer | 3.0.4 | ASR evaluation (WER) |
| pytest | 8.2.2 | Tests |
| jupyter | 1.1.1 | Notebooks (optional) |
| ipykernel | 6.29.5 | Jupyter kernel (optional) |

Install from project root (use `python3 -m pip` if `pip` is not on your PATH, e.g. on macOS):
```bash
pip install -e .
# or: python3 -m pip install -e .
# or: pip install -r requirements.txt  (if present)
```

Optional: test that the LLM gives sensible factual answers (e.g. no hallucinated names): `python3 scripts/test_llm_answer.py`.

### System tools (for ASR and audio)
| Tool | Purpose |
|------|---------|
| **ffmpeg** | Loading audio from file in Hugging Face ASR pipeline and eval |
| **espeak-ng** | Required for **Coqui TTS** (English). Install: **macOS** `brew install espeak-ng`; **Ubuntu** `sudo apt install espeak-ng` |

**Install ffmpeg (pick one):**
- **macOS with Homebrew:** `brew install ffmpeg`
- **macOS without Homebrew:** Install [Homebrew](https://brew.sh) first (`/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"`), then `brew install ffmpeg`. Or use a static build from [evermeet.cx/ffmpeg](https://evermeet.cx/ffmpeg/) and put `ffmpeg` on your `PATH`.
- **Conda:** `conda install -c conda-forge ffmpeg`
- **Ubuntu/Debian:** `sudo apt install ffmpeg`

If ffmpeg is not installed, ASR evaluation in `scripts/08_eval_all.py` is skipped; MT and QA eval still run.

### Optional / extra dependencies
| Package | Purpose | When needed |
|---------|---------|-------------|
| **parler-tts** | AI4Bharat Indic Parler-TTS (better quality for Hindi, Kannada, Telugu, English) | **Recommended** for reply voice; used when `configs/tts.yaml` points to `ai4bharat/indic-parler-tts-pretrained` |
| **sounddevice** | Microphone capture for demo | Only if using `--mic` in `09_run_demo.py` |
| **pyttsx3** | Fallback TTS when other TTS is unavailable | Optional; used automatically in `src/tts/speak.py` if installed |

Install Indic Parler-TTS for best-quality voice (Hindi, Kannada, Telugu, English):
```bash
pip install ".[indic-tts]"
# or: pip install git+https://github.com/huggingface/parler-tts.git
```
Then accept the model agreement at https://huggingface.co/ai4bharat/indic-parler-tts-pretrained (login required).

Install when needed:
```bash
pip install sounddevice    # for --mic
pip install pyttsx3        # for TTS fallback (optional)
```

### External assets (not installed via pip)
| Asset | Location | Approx. size | Source |
|-------|----------|--------------|--------|
| **fastText language-id model** | `models/langid/lid.176.bin` | ~131 MB | [fasttext.cc/docs/en/language-identification.html](https://fasttext.cc/docs/en/language-identification.html) |

Without this file, the pipeline falls back to heuristic/ASR-based language detection.

---

## Hardware Requirements

### Inference only (running the demo / pipeline)

| Resource | Minimum | Recommended |
|----------|---------|-------------|
| **CPU** | Any x86_64 or ARM CPU (e.g. Intel i5 / Apple M1 / AMD Ryzen 5) | 4+ cores for faster inference |
| **RAM** | **8 GB** | **12 GB or more** (NLLB-600M is loaded twice + Whisper + retriever + reader + TTS) |
| **GPU** | Not required (pipeline uses `device="cpu"` by default) | Optional: **≥ 6 GB VRAM** (e.g. GTX 1060 6GB, RTX 3050) if you switch to CUDA |
| **Microphone** | Only if using `--mic`; any standard mic supported by the OS and `sounddevice` | — |

### Training (scripts 03–07, 11)

| Resource | Minimum | Recommended |
|----------|---------|-------------|
| **CPU** | 4 cores | 8+ cores for data loading and preprocessing |
| **RAM** | **16 GB** | **32 GB** for large datasets and comfortable training |
| **GPU** | Not required (training runs on CPU if no CUDA) | **≥ 8 GB VRAM** (e.g. RTX 3070, RTX 2080) for ASR/MT/QA training |
| **Storage** | See [Storage](#storage) below | SSD strongly recommended for datasets and checkpoints |

### Data download and preparation (scripts 01, 02)

| Resource | Requirement |
|----------|-------------|
| **Network** | Stable broadband; multiple GB downloaded from Hugging Face (Common Voice, OPUS, SQuAD, TyDi, etc.) |
| **Storage** | **≥ 15 GB** free for default limits; **≥ 25–30 GB** if increasing `--max-asr`, `--max-mt`, `--max-qa`, `--max-tts` |

---

## Storage

All sizes below are approximate. Actual usage depends on cached models, dataset options, and checkpoints.

### 1. Python environment and project code
| Item | Approx. size |
|------|----------------|
| Virtual environment (`.venv`) with all `pyproject.toml` dependencies | **3–5 GB** |
| Project source and configs | **&lt; 50 MB** |

### 2. Hugging Face / model cache (inference)

Models are downloaded on first use and cached (e.g. under `~/.cache/huggingface/` or `HF_HOME`).

| Model | Config / use | Approx. size |
|-------|------------------|--------------|
| **Whisper** (tiny) | `configs/asr.yaml`: `openai/whisper-tiny` | **~40 MB** |
| **NLLB-200-distilled-600M** | `configs/mt.yaml`: MT to/from English | **~1.2 GB** (loaded twice in current pipeline) |
| **ai4bharat/indic-parler-tts-pretrained** | `configs/tts.yaml`: TTS for Hindi, Tamil, Telugu, Kannada | **~3.75 GB** |
| **google/flan-t5-large** | Description tokenizer for Indic Parler-TTS (auto-downloaded with Indic Parler) | **~3.1 GB** (cached once) |
| **tts_models/en/ljspeech/vits** (Coqui) | `configs/tts.yaml`: TTS for English | **~100 MB** |
| **facebook/mms-tts-*** | Optional TTS fallback (if not using Indic Parler) | **~200–400 MB** per language |
| **fastText lid.176.bin** | `configs/langid.yaml`: language ID | **~131 MB** (in `models/langid/`) |

**Total for inference (first-time download):** **~2.2–2.5 GB** (excluding TTS if using fallback).

### 3. Data directories (after running scripts 01 and 02)

| Path | Content | Approx. size (default limits) |
|------|---------|------------------------------|
| `data/raw/asr/` | Raw ASR manifests + audio (e.g. 2000 samples) | **~500 MB – 2 GB** (depends on audio length) |
| `data/raw/mt/` | Raw MT JSONL (e.g. 10k pairs) | **~50–100 MB** |
| `data/raw/qa/` | Raw QA JSONL (e.g. 8k examples) | **~100–200 MB** |
| `data/raw/tts/` | Raw TTS manifests + audio | **~500 MB – 2 GB** |
| `data/datasets/` | Structured copies (Common Voice, OPUS, etc.) | **~1–3 GB** (overlaps with raw) |
| `data/splits/` | Train/val manifests (JSONL only) | **&lt; 50 MB** |
| `data/processed/` | e.g. `qa_corpus.jsonl` | **&lt; 100 MB** |

**Total data (default):** **~2–5 GB** (audio dominates).

### 4. Artifacts (checkpoints and outputs)

| Path | Content | Approx. size |
|------|---------|--------------|
| `artifacts/checkpoints/asr/` | Trained Whisper checkpoint | **~40–80 MB** (tiny) |
| `artifacts/checkpoints/mt/` | Trained NLLB checkpoint | **~1.2 GB** |
| `artifacts/checkpoints/qa/retriever/` | Encoder + FAISS index | **~100–300 MB** (depends on corpus size) |
| `artifacts/checkpoints/qa/reader/` | Trained QA reader | **~500 MB** |
| `artifacts/checkpoints/tts/` | TTS checkpoint (if trained) | **~200–500 MB** |
| `artifacts/outputs/` | Demo reply WAVs | **&lt; 10 MB** |
| `artifacts/inputs/` | e.g. mic recordings | **&lt; 50 MB** |

**Total artifacts (if all stages trained):** **~2.5–3 GB**.

### 5. Total storage summary

| Scenario | Approx. total free space needed |
|----------|----------------------------------|
| **Inference only** (no training, use pretrained models) | **~8–12 GB** (venv + HF cache + code + minimal data) |
| **Data download + inference** (scripts 01, 02, then demo) | **~15–20 GB** |
| **Full pipeline** (download + train all + checkpoints) | **~25–35 GB** (SSD recommended) |

Always keep **at least 5–10 GB free** beyond the above for OS, temp files, and future updates.

---

## Quick reference

| Use case | RAM | Disk (free) | GPU |
|----------|-----|-------------|-----|
| Demo / inference only | ≥ 8 GB (12 GB preferred) | ≥ 10 GB | Optional (≥ 6 GB VRAM) |
| Data download + demo | ≥ 8 GB | ≥ 20 GB | Optional |
| Training (full) | ≥ 16 GB | ≥ 30 GB | Recommended (≥ 8 GB VRAM) |

**Python:** ≥ 3.10  
**OS:** Windows 10/11, macOS 10.15+, or Linux (Ubuntu 20.04+)
