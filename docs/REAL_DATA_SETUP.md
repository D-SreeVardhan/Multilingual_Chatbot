# Real Data Setup (Required for Top Accuracy)

## 1) Provide required manifests

Create these files with your real data:

- `data/raw/asr/ai4bharat_asr.jsonl`
- `data/raw/tts/indic_tts.jsonl`

Templates:

- `data/raw/asr/ai4bharat_asr.template.jsonl`
- `data/raw/tts/indic_tts.template.jsonl`

## 2) (Recommended) Set Hugging Face token

PowerShell:

```powershell
$env:HF_TOKEN="your_hf_token"
```

## 3) Download with strict required checks

```powershell
.\.venv\Scripts\python.exe scripts/01_download_data.py --max-asr 3000 --max-tts 3000 --max-mt 15000 --max-qa 8000 --strict-required
```

## 4) Prepare train/val splits

```powershell
.\.venv\Scripts\python.exe scripts/02_prepare_data.py
```

## 5) Validate required datasets

```powershell
.\.venv\Scripts\python.exe scripts/10_validate_required_data.py
```

## 6) Run full training with visible logs

```powershell
.\.venv\Scripts\python.exe scripts/11_train_all.py
```

Optional epoch overrides:

```powershell
.\.venv\Scripts\python.exe scripts/11_train_all.py --asr-epochs 10 --mt-epochs 8 --qa-retriever-epochs 6 --qa-reader-epochs 8
```
