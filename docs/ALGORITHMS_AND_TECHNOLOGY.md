# Algorithms and Technology

This document describes the **algorithms and technology** planned and used in the **NLP Voice Doubt Solver** project (Indian languages: Hindi, Tamil, Telugu, Kannada, English).

---

## Pipeline Overview

**End-to-end flow:**  
Audio → **ASR** (speech-to-text) → **Language detection** → **MT** (to English) → **QA** (retrieve + read) → **MT** (to target language) → **TTS** (text-to-speech) → Reply WAV.

| Stage | Purpose |
|-------|---------|
| ASR | Transcribe spoken question to text |
| Language ID | Detect source language (Hindi, Tamil, Telugu, Kannada, English) |
| MT (in) | Translate question to English for QA |
| QA | Retrieve relevant context and extract answer span |
| MT (out) | Translate answer to user’s chosen reply language |
| TTS | Synthesize answer as spoken audio |

Configs: `configs/pipeline.yaml` (orchestration), plus `asr.yaml`, `langid.yaml`, `mt.yaml`, `qa.yaml`, `tts.yaml`.

---

## 1. Automatic Speech Recognition (ASR)

| Aspect | Choice |
|--------|--------|
| **Algorithm / model** | **Whisper** — encoder–decoder, large-scale weakly supervised multilingual ASR |
| **Config** | `configs/asr.yaml` |
| **Default model** | `openai/whisper-tiny` |
| **Technology** | Hugging Face ASR pipeline; **faster-whisper** as preferred inference backend |
| **Training** | Optional fine-tuning via `scripts/03_train_asr.py` (Whisper family) |
| **Evaluation** | WER via **jiwer** |

**Paper reference:** *Robust Speech Recognition via Large-Scale Weak Supervision* (Whisper) — see `docs/PAPER_NOTES.md`.

---

## 2. Language Identification

| Aspect | Choice |
|--------|--------|
| **Algorithm** | **fastText** language-id (supervised classifier) |
| **Config** | `configs/langid.yaml` |
| **Model** | `models/langid/lid.176.bin` (~131 MB) |
| **Fallback** | Whisper language token when fastText model is not present |

---

## 3. Machine Translation (MT)

| Aspect | Choice |
|--------|--------|
| **Algorithm** | **Transformer** encoder–decoder (NLLB family) |
| **Config** | `configs/mt.yaml` |
| **Model** | `facebook/nllb-200-distilled-600M` |
| **Role** | Source language → English (for QA); English answer → target language |
| **Training** | Optional via `scripts/04_train_mt.py` |
| **Evaluation** | **sacrebleu** (BLEU) |

**Paper reference:** *Attention Is All You Need*; NLLB/Transformer for multilingual MT — see `docs/PAPER_NOTES.md`.

---

## 4. Question Answering (QA)

Two-stage: **retriever** (find relevant passages) then **reader** (extract answer span).

### 4.1 Retriever

| Aspect | Choice |
|--------|--------|
| **Algorithm** | **Sentence-BERT** style: siamese/triplet contrastive embeddings + **FAISS** nearest-neighbor search |
| **Config** | `configs/qa.yaml` (retriever section) |
| **Model** | `sentence-transformers/all-MiniLM-L6-v2` |
| **Training** | Optional via `scripts/05_train_qa_retriever.py` |
| **Index** | FAISS index at `artifacts/checkpoints/qa/retriever/faiss.index` |

### 4.2 Reader

| Aspect | Choice |
|--------|--------|
| **Algorithm** | **BERT-style** span extraction (bidirectional encoder fine-tuned for QA) |
| **Config** | `configs/qa.yaml` (reader section) |
| **Model** | `deepset/roberta-base-squad2` |
| **Training** | Optional via `scripts/06_train_qa_reader.py` |

**Paper references:** BERT (bidirectional encoders for QA); Sentence-BERT (semantic embeddings + retrieval) — see `docs/PAPER_NOTES.md`.

**Data:** SQuAD, TyDi QA, etc.; corpus in `data/processed/qa_corpus.jsonl`.

---

## 5. Text-to-Speech (TTS)

| Aspect | Choice |
|--------|--------|
| **Algorithm / model** | **Indic Parler-TTS** (AI4Bharat) for Hindi, Tamil, Telugu, Kannada; **Coqui TTS** (VITS/ljspeech) for English |
| **Config** | `configs/tts.yaml` (`model_by_lang` per target language) |
| **Indic** | `ai4bharat/indic-parler-tts-pretrained`; description tokenizer from `model.config.text_encoder._name_or_path` (e.g. flan-t5-large). Long text is split into sentence chunks and concatenated. |
| **English** | `tts_models/en/ljspeech/vits` (Coqui); requires espeak-ng. |
| **Training** | `scripts/07_train_tts.py` is a no-op; pipeline uses **pretrained** models |
| **Fallback** | **pyttsx3** (system TTS) when configured; no English TTS fallback for Indic text (avoids wrong pronunciation) |

---

## 6. Supporting Technology

| Category | Technology |
|----------|------------|
| **Frameworks** | PyTorch, Hugging Face `transformers`, `datasets`, `evaluate`, `accelerate` |
| **Audio** | `torchaudio`, `soundfile`; **ffmpeg** for loading and evaluation |
| **Embeddings / search** | **sentence-transformers**, **faiss-cpu** (or faiss-gpu) |
| **Optional** | **sounddevice** (microphone), **pyttsx3** (TTS fallback) |

---

## Quick Reference Table

| Stage | Algorithm / technology | Main model / asset |
|-------|------------------------|--------------------|
| **ASR** | Whisper (weakly supervised multilingual) | `openai/whisper-tiny`; faster-whisper |
| **Language ID** | fastText classifier | `lid.176.bin` |
| **MT** | NLLB Transformer (encoder–decoder) | `facebook/nllb-200-distilled-600M` |
| **QA retriever** | Sentence-BERT + FAISS | `all-MiniLM-L6-v2` |
| **QA reader** | BERT/RoBERTa span extraction | `roberta-base-squad2` |
| **TTS** | Indic Parler-TTS (Indic) + Coqui TTS (English) | `ai4bharat/indic-parler-tts-pretrained`, `tts_models/en/ljspeech/vits` |

---

## Related Documents

- [REQUIREMENTS.md](REQUIREMENTS.md) — Hardware and software requirements, storage, dependencies
- [PAPER_NOTES.md](PAPER_NOTES.md) — Design choices and paper references
- [README.md](../README.md) — Setup, quick start, and pipeline overview
- [DELIVERABLE.md](DELIVERABLE.md) — Deliverable state and quick run
