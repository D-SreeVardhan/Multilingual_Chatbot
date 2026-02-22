# Indian Languages Support

This pipeline is built for **Indian languages**: voice input and text-to-speech reply in Hindi, Tamil, Telugu, Kannada, and English.

## Language and script codes

We use **NLLB/FLORES-style codes** (language_script) everywhere so ASR, language ID, MT, and TTS stay consistent:

| Language | Code       | Script     | Notes                    |
|----------|------------|------------|--------------------------|
| Hindi    | `hin_Deva` | Devanagari | Default output language  |
| Tamil    | `tam_Taml` | Tamil      |                          |
| Telugu   | `tel_Telu` | Telugu     |                          |
| Kannada  | `kan_Knda` | Kannada    |                          |
| English  | `eng_Latn` | Latin      | Used for QA in the middle |

Mapping from short codes (e.g. fastText or Common Voice) to these is in `src/pipeline/run_inference.py` (`_langid_to_nllb`): `hi` → `hin_Deva`, `ta` → `tam_Taml`, `te` → `tel_Telu`, `kn` → `kan_Knda`, `en` → `eng_Latn`.

## TTS model per language

The pipeline picks the TTS model from the **target reply language** via `configs/tts.yaml` → `model_by_lang`:

- **Indic (Hindi, Tamil, Telugu, Kannada):** **Indic Parler-TTS** (`ai4bharat/indic-parler-tts-pretrained`) for correct pronunciation. One-time download ~3.75 GB; pre-download with `python3 scripts/download_indic_parler_tts.py`.
- **English:** **Coqui TTS** (`tts_models/en/ljspeech/vits`). Requires `pip install TTS` and `brew install espeak-ng` (macOS) or system espeak-ng.
- **Fallback:** If Indic Parler is unavailable, the app does **not** use the English TTS model for Indic text (to avoid wrong pronunciation). User sees translated text and “Audio unavailable.” Optional: **pyttsx3** is tried when configured; it may use a system voice for the target language if available.

If a code is missing from `model_by_lang`, the pipeline falls back to `model_name`.

## Data and models

- **ASR:** Whisper (optionally fine-tuned); supports the languages above.
- **Language ID:** fastText `lid.176.bin`; covers many Indic languages; fallback to ASR language token when missing or low confidence.
- **MT:** NLLB-200 (e.g. distilled 600M); uses the same codes for source/target.
- **QA:** English (SQuAD/TyDi); answers are translated into the chosen Indian language.
- **TTS:** Indic Parler-TTS for Indic languages, Coqui TTS for English (see `configs/tts.yaml`).

## Adding more Indic languages

To add e.g. Bengali or Marathi:

1. Add the NLLB code to `_langid_to_nllb` in `run_inference.py` (e.g. `bn` → `ben_Beng`, `mr` → `mar_Deva`).
2. Add the option to the demo’s `SUPPORTED_TARGET_LANGS` in `scripts/09_run_demo.py`.
3. If you have a TTS model for that language, add it to `model_by_lang` in `configs/tts.yaml`.
4. Use NLLB and (if needed) fastText for that language; no code changes required for MT once the code is in the mapping.
