from __future__ import annotations

import argparse
from pathlib import Path
import random
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.io import read_jsonl, write_jsonl


def _require_rows(path: str) -> list[dict]:
    rows = read_jsonl(path)
    if not rows:
        raise SystemExit(
            f"Missing or empty raw file: {path}. "
            "Run scripts/01_download_data.py first."
        )
    return rows


def _split_rows(rows: list[dict], val_ratio: float = 0.1, seed: int = 42) -> tuple[list[dict], list[dict]]:
    if not rows:
        return [], []
    rng = random.Random(seed)
    shuffled = list(rows)
    rng.shuffle(shuffled)
    val_size = max(1, int(len(shuffled) * val_ratio))
    return shuffled[val_size:], shuffled[:val_size]


def _prepare_asr(val_ratio: float, seed: int) -> tuple[int, int]:
    rows = _require_rows("data/raw/asr/raw_asr.jsonl")
    rows = [
        r
        for r in rows
        if r.get("audio_path")
        and Path(str(r["audio_path"])).exists()
        and r.get("text")
    ]
    if not rows:
        raise SystemExit(
            "ASR raw rows exist but none have valid audio files/text. "
            "Download real ASR audio first."
        )
    train, val = _split_rows(rows, val_ratio=val_ratio, seed=seed)
    write_jsonl("data/splits/asr_train.jsonl", train)
    write_jsonl("data/splits/asr_val.jsonl", val)
    return len(train), len(val)


def _prepare_mt(val_ratio: float, seed: int) -> tuple[int, int]:
    rows = _require_rows("data/raw/mt/raw_mt.jsonl")
    rows = [r for r in rows if r.get("source") and r.get("target")]
    if not rows:
        raise SystemExit("MT raw rows exist but none have non-empty source/target.")
    train, val = _split_rows(rows, val_ratio=val_ratio, seed=seed)
    write_jsonl("data/splits/mt_train.jsonl", train)
    write_jsonl("data/splits/mt_val.jsonl", val)
    return len(train), len(val)


def _prepare_qa(val_ratio: float, seed: int) -> tuple[int, int, int]:
    rows = _require_rows("data/raw/qa/raw_qa.jsonl")
    rows = [r for r in rows if r.get("question") and r.get("context")]
    if not rows:
        raise SystemExit("QA raw rows exist but none have non-empty question/context.")
    train, val = _split_rows(rows, val_ratio=val_ratio, seed=seed)

    reader_train = []
    reader_val = []
    retriever_train = []
    corpus = []
    seen_contexts = set()

    for row in train:
        context = str(row.get("context", "")).strip()
        question = str(row.get("question", "")).strip()
        answers = row.get("answers", {"text": [], "answer_start": []})
        ex = {
            "id": row.get("id", ""),
            "question": question,
            "context": context,
            "answers": answers,
        }
        reader_train.append(ex)
        if question and context:
            retriever_train.append({"query": question, "positive": context})
        if context and context not in seen_contexts:
            seen_contexts.add(context)
            corpus.append({"id": row.get("id", f"doc-{len(corpus)}"), "context": context})

    for row in val:
        reader_val.append(
            {
                "id": row.get("id", ""),
                "question": str(row.get("question", "")).strip(),
                "context": str(row.get("context", "")).strip(),
                "answers": row.get("answers", {"text": [], "answer_start": []}),
            }
        )

    write_jsonl("data/splits/qa_retriever_train.jsonl", retriever_train)
    write_jsonl("data/processed/qa_corpus.jsonl", corpus)
    write_jsonl("data/splits/qa_reader_train.jsonl", reader_train)
    write_jsonl("data/splits/qa_reader_val.jsonl", reader_val)
    return len(retriever_train), len(reader_train), len(reader_val)


def _prepare_tts(val_ratio: float, seed: int) -> tuple[int, int]:
    rows = _require_rows("data/raw/tts/raw_tts.jsonl")
    rows = [
        r
        for r in rows
        if r.get("audio_path")
        and Path(str(r["audio_path"])).exists()
        and r.get("text")
    ]
    if not rows:
        raise SystemExit(
            "TTS raw rows exist but none have valid audio files/text. "
            "Download real TTS audio first."
        )
    train, val = _split_rows(rows, val_ratio=val_ratio, seed=seed)
    write_jsonl("data/splits/tts_train.jsonl", train)
    write_jsonl("data/splits/tts_val.jsonl", val)
    return len(train), len(val)


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare train/val manifests from downloaded raw JSONL files.")
    parser.add_argument("--val-ratio", type=float, default=0.1, help="Validation ratio in range (0,1).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for deterministic splitting.")
    args = parser.parse_args()

    if not (0.0 < args.val_ratio < 1.0):
        raise SystemExit("--val-ratio must be between 0 and 1.")

    Path("data/splits").mkdir(parents=True, exist_ok=True)
    Path("data/processed").mkdir(parents=True, exist_ok=True)

    asr_train, asr_val = _prepare_asr(args.val_ratio, args.seed)
    mt_train, mt_val = _prepare_mt(args.val_ratio, args.seed)
    qa_retr, qa_train, qa_val = _prepare_qa(args.val_ratio, args.seed)
    tts_train, tts_val = _prepare_tts(args.val_ratio, args.seed)

    print("Prepared manifests from raw datasets:")
    print(f"- ASR train/val: {asr_train}/{asr_val}")
    print(f"- MT train/val: {mt_train}/{mt_val}")
    print(f"- QA retriever train: {qa_retr}")
    print(f"- QA reader train/val: {qa_train}/{qa_val}")
    print(f"- TTS train/val: {tts_train}/{tts_val}")


if __name__ == "__main__":
    main()
