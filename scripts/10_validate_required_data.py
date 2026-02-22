from __future__ import annotations

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.io import read_jsonl


def _count_by(rows: list[dict], key: str) -> dict[str, int]:
    out: dict[str, int] = {}
    for row in rows:
        k = str(row.get(key, "unknown"))
        out[k] = out.get(k, 0) + 1
    return out


def main() -> None:
    asr_rows = read_jsonl("data/raw/asr/raw_asr.jsonl")
    tts_rows = read_jsonl("data/raw/tts/raw_tts.jsonl")
    mt_rows = read_jsonl("data/raw/mt/raw_mt.jsonl")
    qa_rows = read_jsonl("data/raw/qa/raw_qa.jsonl")

    asr_sources = _count_by(asr_rows, "source")
    tts_sources = _count_by(tts_rows, "source")
    mt_datasets = _count_by(mt_rows, "dataset")
    qa_datasets = _count_by(qa_rows, "dataset")

    print("Dataset validation summary:")
    print(f"- ASR rows: {len(asr_rows)} | by source: {asr_sources}")
    print(f"- TTS rows: {len(tts_rows)} | by source: {tts_sources}")
    print(f"- MT rows: {len(mt_rows)} | by dataset: {mt_datasets}")
    print(f"- QA rows: {len(qa_rows)} | by dataset: {qa_datasets}")

    problems: list[str] = []
    if asr_sources.get("common_voice", 0) == 0:
        problems.append("Missing Common Voice ASR rows")
    if asr_sources.get("ai4bharat", 0) == 0:
        problems.append("Missing AI4Bharat ASR rows (add data/raw/asr/ai4bharat_asr.jsonl)")
    if tts_sources.get("indic_tts", 0) == 0:
        problems.append("Missing Indic TTS rows (add data/raw/tts/indic_tts.jsonl)")
    if len(mt_rows) == 0:
        problems.append("Missing OPUS MT rows")
    if len(qa_rows) == 0:
        problems.append("Missing SQuAD/TyDi QA rows")
    if not Path("models/langid/lid.176.bin").exists():
        problems.append("Missing fastText model: models/langid/lid.176.bin")

    if problems:
        print("\nRequired-data gaps:")
        for p in problems:
            print(f"- {p}")
        raise SystemExit(1)

    print("\nAll required datasets are present.")


if __name__ == "__main__":
    main()
