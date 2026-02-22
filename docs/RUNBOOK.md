# Runbook: Voice-Based Multilingual Doubt Solver

## 0. Web UI (streaming)

The recommended way to run the pipeline is the web app: `python3 app.py` then open http://127.0.0.1:5050. The UI uses **streaming** (SSE): transcript, question in English, and answer in English appear as each step completes; the answer streams in token-by-token. A **Stop** button cancels the request. The first request can take several minutes (HF LLM and TTS load); later requests are faster. See [CHANGELOG.md](../CHANGELOG.md) for streaming and UI details.

## 1. Environment (once)

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -e .
```

## 2. Data You Need

ASR:
- Mozilla Common Voice
- Google FLEURS

MT:
- OPUS parallel corpora
- FLORES-200 (evaluation)

QA:
- SQuAD (warmup)
- TyDi QA / MLQA / XQuAD
- Your custom student doubts + notes/textbook passages

TTS:
- Indic Parler-TTS for Hindi/Tamil/Telugu/Kannada (pre-download: `python3 scripts/download_indic_parler_tts.py`)
- Coqui TTS for English (requires espeak-ng)
- Optional: pyttsx3 as fallback

Language ID:
- FastText `lid.176.bin` in `models/langid/lid.176.bin`

## 3. Required Data Formats

`data/splits/asr_train.jsonl`:
```json
{"audio_path":"data/raw/asr/a.wav","text":"student sentence"}
```

`data/splits/mt_train.jsonl`:
```json
{"source":"input language sentence","target":"english sentence"}
```

`data/processed/qa_corpus.jsonl`:
```json
{"id":"doc-1","context":"knowledge passage"}
```

`data/splits/qa_reader_train.jsonl`:
```json
{"id":"q1","question":"...","context":"...","answers":{"text":["..."],"answer_start":[12]}}
```

`data/splits/tts_train.jsonl`:
```json
{"audio_path":"data/raw/tts/a.wav","text":"tts text"}
```

## 4. Notebook Execution Order

1. `notebooks/00_Project_Setup.ipynb`
2. `notebooks/01_Data_Preparation.ipynb`
3. `notebooks/02_ASR_Training.ipynb`
4. `notebooks/03_MT_Training.ipynb`
5. `notebooks/04_QA_Training.ipynb`
6. `notebooks/05_TTS_Training.ipynb`
7. `notebooks/06_End_to_End_Demo.ipynb`

## 5. CLI Execution Order

```bash
python scripts/01_download_data.py
python scripts/02_prepare_data.py
python scripts/03_train_asr.py
python scripts/04_train_mt.py
python scripts/05_train_qa_retriever.py
python scripts/06_train_qa_reader.py
python scripts/07_train_tts.py
python scripts/08_eval_all.py
python scripts/09_run_demo.py --audio data/raw/asr/sample1.wav
```

## 6. What to Monitor While Training

ASR:
- WER/CER

MT:
- BLEU/chrF

QA:
- Retriever Recall@k
- Reader EM/F1

TTS:
- MOS and intelligibility

System:
- End-to-end latency and answer correctness

