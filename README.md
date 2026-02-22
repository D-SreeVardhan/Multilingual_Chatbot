# NLP Voice Doubt Solver (Indian Languages)

Multilingual voice pipeline for **Indian languages**: speak a question in Hindi, Tamil, Telugu, Kannada, or English → get an answer in your chosen language with spoken reply.

**Pipeline:** Audio → ASR (speech-to-text) → Language detection → Translate to English → QA (retrieve + read) → Translate answer to target language → TTS (text-to-speech) → Reply WAV.

## Supported languages and scripts

| Language | Code (NLLB/FLORES) | Script  |
|----------|--------------------|---------|
| Hindi    | `hin_Deva`         | Devanagari |
| Tamil    | `tam_Taml`         | Tamil   |
| Telugu   | `tel_Telu`         | Telugu  |
| Kannada  | `kan_Knda`         | Kannada |
| English  | `eng_Latn`         | Latin   |

Configs and pipeline use these codes consistently. See [docs/REQUIREMENTS.md](docs/REQUIREMENTS.md) for hardware/software requirements and storage.

## Setup

1. **Python ≥ 3.10** required.

2. **Create a virtual environment and install dependencies:**
   ```bash
   python -m venv .venv
   .venv\Scripts\activate   # Windows
   # source .venv/bin/activate  # macOS/Linux
   pip install -r requirements.txt
   # or: pip install -e .
   ```

3. **Optional:** For microphone input in the demo, install `sounddevice`:
   ```bash
   pip install sounddevice
   ```

4. **Optional:** Download the fastText language-ID model for better language detection:
   - Get [lid.176.bin](https://fasttext.cc/docs/en/language-identification.html) and place it at `models/langid/lid.176.bin`.

## Web UI (recommended)

Run the web interface for upload-and-answer:

```bash
python app.py
# or: ./run_web.sh
```

Then open **http://127.0.0.1:5050** (or the port shown in the terminal) in your browser. Paste text, upload a WAV file, or **record voice** (tap mic to start/stop). Choose the reply language (Hindi, Tamil, Telugu, Kannada, English) and click **Get answer**. The UI streams progress: transcript → question in English → answer in English (token-by-token, GPT-style) → translated answer and spoken reply. Click **Stop** to cancel and keep partial results. For real speech-to-text (not demo), install **faster-whisper** (`python3 -m pip install faster-whisper`); the first request may download the small Whisper model. For better factual answers when Ollama is not running, the app uses the Qwen2-1.5B Hugging Face fallback (see `configs/llm.yaml`). For Indic voice, run `python3 scripts/download_indic_parler_tts.py` once to pre-download the TTS model.

## Quick start (CLI)

If you already have pretrained checkpoints and data:

```bash
python scripts/09_run_demo.py --no-mic --audio data/raw/asr/sample1.wav --allow-fallback
```

With microphone (records a few seconds, then runs pipeline):

```bash
python scripts/09_run_demo.py --mic --interactive-lang --allow-fallback
```

Use `--list-languages` to see output language codes. Use `--output path/reply.wav` to set the reply audio path.

## Full workflow (data + training + demo)

Run from the **project root**:

1. **Download datasets** (Common Voice, OPUS, SQuAD/TyDi, etc.):
   ```bash
   python scripts/01_download_data.py
   ```

2. **Prepare train/val splits:**
   ```bash
   python scripts/02_prepare_data.py
   ```

3. **Train models** (optional; use pretrained if you skip):
   ```bash
   python scripts/03_train_asr.py --epochs 1
   python scripts/04_train_mt.py --epochs 1
   python scripts/05_train_qa_retriever.py --epochs 1
   python scripts/06_train_qa_reader.py --epochs 1
   # scripts/07_train_tts.py is a no-op; TTS uses pretrained MMS-TTS per language
   ```
   Or run all training: `python scripts/11_train_all.py --asr-epochs 1 --mt-epochs 1`

4. **Run the demo:**
   ```bash
   python scripts/09_run_demo.py --no-mic --audio data/raw/asr/sample1.wav
   ```

## Config and layout

- **Configs:** `configs/pipeline.yaml` (orchestrates), `configs/asr.yaml`, `configs/mt.yaml`, `configs/qa.yaml`, `configs/tts.yaml`, `configs/langid.yaml`.
- **Data:** `data/raw/`, `data/splits/`, `data/processed/` after 01 and 02.
- **Checkpoints:** `artifacts/checkpoints/` (ASR, MT, QA retriever/reader, TTS).
- **Docs:** [docs/REQUIREMENTS.md](docs/REQUIREMENTS.md) (hardware/software and storage), [docs/ALGORITHMS_AND_TECHNOLOGY.md](docs/ALGORITHMS_AND_TECHNOLOGY.md) (algorithms and technology), [docs/LAPTOP_MODE.md](docs/LAPTOP_MODE.md). [CHANGELOG.md](CHANGELOG.md) lists patch notes and recent fixes.

## TTS per language

The pipeline uses **Indic Parler-TTS** (`ai4bharat/indic-parler-tts-pretrained`) for Hindi, Tamil, Telugu, and Kannada (correct pronunciation), and **Coqui TTS** (`tts_models/en/ljspeech/vits`) for English. See `configs/tts.yaml` and [docs/REQUIREMENTS.md](docs/REQUIREMENTS.md).

**First-time Indic voice:** The Indic Parler model (~3.75 GB) is downloaded on first use. To pre-download so the app loads from cache:

```bash
python3 scripts/download_indic_parler_tts.py
```

Then run the app; the first Indic request may take a few minutes to load the model, then synthesis runs. No timeout is applied—the pipeline waits until TTS finishes.

## Pushing to GitHub

After creating a new repository on GitHub (do not initialize with README), run:

```bash
git remote add origin https://github.com/YOUR_USERNAME/YOUR_REPO.git
git branch -M main
git push -u origin main
```

Replace `YOUR_USERNAME` and `YOUR_REPO` with your GitHub username and repository name.

## License and references

- Models: Whisper (OpenAI), NLLB (Meta), sentence-transformers, RoBERTa SQuAD, Indic Parler-TTS (AI4Bharat), Coqui TTS, fastText — see their respective licenses.
- Data: Common Voice, OPUS-100, SQuAD, TyDi QA — see their respective terms.
