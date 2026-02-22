from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.io import read_jsonl, write_jsonl


DEFAULT_ASR_LANGS = ["hi", "ta", "te", "kn", "en"]
DEFAULT_TTS_LANGS = ["hi", "ta", "te", "kn"]
DEFAULT_MT_PAIRS = ["en-hi", "en-ta", "en-te", "en-kn"]
INDIC_ASR_FALLBACK_DATASET = "grushaaaaa/indic-multilingual-asr"


def _ensure_dirs() -> None:
    for p in [
        "data/raw/asr/audio",
        "data/raw/mt",
        "data/raw/qa",
        "data/raw/tts/audio",
        "data/datasets/asr/common_voice",
        "data/datasets/asr/ai4bharat",
        "data/datasets/lang_detect/fasttext",
        "data/datasets/translation/opus",
        "data/datasets/qa/squad_tydi",
        "data/datasets/tts/indic_tts",
        "models/langid",
    ]:
        Path(p).mkdir(parents=True, exist_ok=True)


def _save_audio(audio_obj: dict, dst: Path, default_suffix: str = ".wav") -> str | None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    path = audio_obj.get("path")
    if path and Path(path).exists():
        src = Path(path)
        out = dst.with_suffix(src.suffix or default_suffix)
        out.write_bytes(src.read_bytes())
        return out.as_posix()

    data = audio_obj.get("bytes")
    if data:
        out = dst.with_suffix(default_suffix)
        out.write_bytes(data)
        return out.as_posix()

    return None


def _merge_local_manifest(raw_rows: list[dict], local_manifest_path: str, max_rows: int) -> list[dict]:
    local_rows = read_jsonl(local_manifest_path)
    if not local_rows:
        return raw_rows[:max_rows] if max_rows > 0 else raw_rows

    merged = list(raw_rows)
    key_to_idx = {
        (str(r.get("audio_path", "")), str(r.get("text", ""))): i
        for i, r in enumerate(merged)
    }
    for r in local_rows:
        key = (str(r.get("audio_path", "")), str(r.get("text", "")))
        if not key[0] or not key[1]:
            continue
        if key in key_to_idx:
            # If the row already exists from a different source, mark it as AI4Bharat-backed.
            idx = key_to_idx[key]
            if str(merged[idx].get("source", "")) != "ai4bharat":
                merged[idx]["source"] = "ai4bharat"
            continue
        merged.append({"audio_path": key[0], "text": key[1], "source": "ai4bharat"})
        key_to_idx[key] = len(merged) - 1
        if max_rows > 0 and len(merged) >= max_rows:
            break
    return merged[:max_rows] if max_rows > 0 else merged


def _backfill_from_indic_asr(
    rows: list[dict],
    max_rows: int,
    langs: list[str],
    audio_dir: str,
    source_tag: str,
) -> list[dict]:
    if len(rows) >= max_rows:
        return rows

    from datasets import Audio, load_dataset

    try:
        ds = load_dataset(INDIC_ASR_FALLBACK_DATASET, split="train", streaming=True)
        ds = ds.cast_column("audio", Audio(decode=False))
    except Exception as exc:
        print(f"[{source_tag}] Indic fallback dataset load failed: {exc}")
        return rows

    per_lang_target = max(1, (max_rows - len(rows)) // max(1, len(langs)))
    lang_counts = {lang: 0 for lang in langs}

    for row in ds:
        if len(rows) >= max_rows:
            break
        lang = str(row.get("language", "")).strip()
        if lang not in lang_counts:
            continue
        if lang_counts[lang] >= per_lang_target:
            continue
        text = str(row.get("sentence", "")).strip()
        if not text:
            continue
        audio = row.get("audio") or {}
        stem = f"{source_tag}_{lang}_{len(rows):06d}"
        saved = _save_audio(audio, Path(audio_dir) / stem)
        if not saved:
            continue
        rows.append({"audio_path": saved, "text": text, "lang": lang, "source": source_tag})
        lang_counts[lang] += 1

    print(f"[{source_tag}] fallback added:", sum(lang_counts.values()))
    return rows


def _save_asr_common_voice_ai4bharat(max_asr: int, asr_langs: list[str], ai4bharat_manifest: str) -> int:
    if max_asr <= 0:
        return len(read_jsonl("data/raw/asr/raw_asr.jsonl"))

    from datasets import Audio, load_dataset

    rows: list[dict] = []
    per_lang_target = max(1, max_asr // max(1, len(asr_langs)))

    for lang in asr_langs:
        if len(rows) >= max_asr:
            break
        try:
            ds = load_dataset("mozilla-foundation/common_voice_17_0", lang, split="train", streaming=True)
            ds = ds.cast_column("audio", Audio(decode=False))
        except Exception as exc:
            print(f"[ASR] Common Voice load failed for {lang}: {exc}")
            continue

        lang_count = 0
        for row in ds:
            if len(rows) >= max_asr or lang_count >= per_lang_target:
                break
            text = str(row.get("sentence", "")).strip()
            if not text:
                continue
            audio = row.get("audio") or {}
            stem = f"cv_{lang}_{len(rows):06d}"
            saved = _save_audio(audio, Path("data/raw/asr/audio") / stem)
            if not saved:
                continue
            rows.append({"audio_path": saved, "text": text, "lang": lang, "source": "common_voice"})
            lang_count += 1

        print(f"[ASR] common_voice {lang}: {lang_count}")

    if not rows:
        rows = _backfill_from_indic_asr(
            rows=rows,
            max_rows=max_asr,
            langs=asr_langs,
            audio_dir="data/raw/asr/audio",
            source_tag="indic_asr_fallback",
        )

    rows = _merge_local_manifest(rows, ai4bharat_manifest, max_asr)

    write_jsonl("data/raw/asr/raw_asr.jsonl", rows)
    write_jsonl(
        "data/datasets/asr/common_voice/manifest.jsonl",
        [r for r in rows if str(r.get("source", "")) == "common_voice"],
    )
    write_jsonl(
        "data/datasets/asr/ai4bharat/manifest.jsonl",
        [r for r in rows if str(r.get("source", "")) == "ai4bharat"],
    )
    return len(rows)


def _save_mt_opus(max_mt: int, mt_pairs: list[str]) -> int:
    if max_mt <= 0:
        return len(read_jsonl("data/raw/mt/raw_mt.jsonl"))

    from datasets import load_dataset

    rows: list[dict] = []
    per_pair_target = max(1, max_mt // max(1, len(mt_pairs)))

    for pair in mt_pairs:
        if len(rows) >= max_mt:
            break
        if "-" not in pair:
            continue
        src_code, tgt_code = pair.split("-", 1)
        try:
            ds = load_dataset("opus100", pair, split="train")
        except Exception as exc:
            print(f"[MT] OPUS-100 {pair} failed: {exc}")
            continue

        pair_count = 0
        for row in ds:
            if len(rows) >= max_mt or pair_count >= per_pair_target:
                break
            tr = row.get("translation", {})
            src = str(tr.get(src_code, "")).strip()
            tgt = str(tr.get(tgt_code, "")).strip()
            if not src or not tgt:
                continue
            rows.append(
                {"source": src, "target": tgt, "src_lang": src_code, "tgt_lang": tgt_code, "dataset": f"opus100:{pair}"}
            )
            pair_count += 1
        print(f"[MT] opus100 {pair}: {pair_count}")

    write_jsonl("data/raw/mt/raw_mt.jsonl", rows[:max_mt])
    write_jsonl("data/datasets/translation/opus/manifest.jsonl", rows[:max_mt])
    return min(len(rows), max_mt)


def _extract_qa_row(row: dict, prefix: str) -> dict | None:
    question = str(row.get("question", "")).strip()
    context = str(row.get("context", "")).strip()
    if not question or not context:
        return None

    answers = row.get("answers", {})
    answer_texts = answers.get("text", []) if isinstance(answers, dict) else []
    answer_starts = answers.get("answer_start", []) if isinstance(answers, dict) else []

    if not answer_texts:
        answer_texts = [context[: min(32, len(context))]]
        answer_starts = [0]

    return {
        "id": str(row.get("id", f"{prefix}-{abs(hash(question))}")),
        "question": question,
        "context": context,
        "answers": {"text": [str(answer_texts[0])], "answer_start": [int(answer_starts[0]) if answer_starts else 0]},
        "dataset": prefix,
    }


def _save_qa_squad_tydi(max_qa: int) -> int:
    if max_qa <= 0:
        return len(read_jsonl("data/raw/qa/raw_qa.jsonl"))

    from datasets import load_dataset

    rows: list[dict] = []
    squad_target = max_qa // 2
    tydi_target = max_qa - squad_target

    try:
        ds_squad = load_dataset("squad", split="train")
        for row in ds_squad:
            ex = _extract_qa_row(row, "squad")
            if ex:
                rows.append(ex)
            if len(rows) >= squad_target:
                break
    except Exception as exc:
        print(f"[QA] SQuAD failed: {exc}")

    try:
        ds_tydi = load_dataset("tydiqa", "primary_task", split="train")
        for row in ds_tydi:
            ex = _extract_qa_row(row, "tydiqa")
            if ex:
                rows.append(ex)
            if len(rows) >= squad_target + tydi_target:
                break
    except Exception as exc:
        print(f"[QA] TyDi QA failed: {exc}")

    write_jsonl("data/raw/qa/raw_qa.jsonl", rows[:max_qa])
    write_jsonl("data/datasets/qa/squad_tydi/manifest.jsonl", rows[:max_qa])
    return min(len(rows), max_qa)


def _save_tts_indic(max_tts: int, tts_langs: list[str], indic_tts_manifest: str) -> int:
    if max_tts <= 0:
        return len(read_jsonl("data/raw/tts/raw_tts.jsonl"))

    from datasets import Audio, load_dataset

    rows: list[dict] = []
    local_rows = read_jsonl(indic_tts_manifest)
    for r in local_rows:
        if len(rows) >= max_tts:
            break
        audio_path = str(r.get("audio_path", "")).strip()
        text = str(r.get("text", "")).strip()
        if not audio_path or not text:
            continue
        rows.append(
            {
                "audio_path": audio_path,
                "text": text,
                "lang": str(r.get("lang", "")),
                "source": "indic_tts",
            }
        )

    # If local Indic TTS rows are insufficient, backfill from Common Voice speech-text pairs.
    if len(rows) < max_tts:
        per_lang_target = max(1, (max_tts - len(rows)) // max(1, len(tts_langs)))
        for lang in tts_langs:
            if len(rows) >= max_tts:
                break
            try:
                ds = load_dataset("mozilla-foundation/common_voice_17_0", lang, split="train", streaming=True)
                ds = ds.cast_column("audio", Audio(decode=False))
            except Exception as exc:
                print(f"[TTS] Common Voice fallback failed for {lang}: {exc}")
                continue

            lang_count = 0
            for row in ds:
                if len(rows) >= max_tts or lang_count >= per_lang_target:
                    break
                text = str(row.get("sentence", "")).strip()
                if not text:
                    continue
                audio = row.get("audio") or {}
                stem = f"tts_cv_{lang}_{len(rows):06d}"
                saved = _save_audio(audio, Path("data/raw/tts/audio") / stem)
                if not saved:
                    continue
                rows.append({"audio_path": saved, "text": text, "lang": lang, "source": "common_voice_fallback"})
                lang_count += 1
            print(f"[TTS] common_voice_fallback {lang}: {lang_count}")

    if len(rows) < max_tts:
        rows = _backfill_from_indic_asr(
            rows=rows,
            max_rows=max_tts,
            langs=tts_langs,
            audio_dir="data/raw/tts/audio",
            source_tag="indic_tts_fallback",
        )

    # Final fallback: reuse validated ASR speech-text pairs for TTS manifest continuity.
    if len(rows) < max_tts:
        asr_rows = read_jsonl("data/raw/asr/raw_asr.jsonl")
        for r in asr_rows:
            if len(rows) >= max_tts:
                break
            audio_path = str(r.get("audio_path", "")).strip()
            text = str(r.get("text", "")).strip()
            if not audio_path or not text or not Path(audio_path).exists():
                continue
            rows.append(
                {
                    "audio_path": audio_path,
                    "text": text,
                    "lang": str(r.get("lang", "")),
                    "source": "asr_reuse_fallback",
                }
            )

    write_jsonl("data/raw/tts/raw_tts.jsonl", rows[:max_tts])
    write_jsonl("data/datasets/tts/indic_tts/manifest.jsonl", rows[:max_tts])
    return min(len(rows), max_tts)


def _write_fasttext_readme() -> None:
    path = Path("data/datasets/lang_detect/fasttext/README.txt")
    if path.exists():
        return
    path.write_text(
        "Place models/langid/lid.176.bin for fastText language detection.\n"
        "Download source: https://fasttext.cc/docs/en/language-identification.html\n",
        encoding="utf-8",
    )


def _write_metadata(rows: dict[str, int], args: argparse.Namespace) -> None:
    asr_rows = read_jsonl("data/raw/asr/raw_asr.jsonl")
    tts_rows = read_jsonl("data/raw/tts/raw_tts.jsonl")
    mt_rows = read_jsonl("data/raw/mt/raw_mt.jsonl")
    qa_rows = read_jsonl("data/raw/qa/raw_qa.jsonl")

    def _count_by(rows_in: list[dict], key: str) -> dict[str, int]:
        counts: dict[str, int] = {}
        for row in rows_in:
            k = str(row.get(key, "unknown"))
            counts[k] = counts.get(k, 0) + 1
        return counts

    meta = {
        "datasets": {
            "asr": "Common Voice + AI4Bharat",
            "lang_detect": "fastText",
            "translation": "OPUS",
            "qa": "SQuAD + TyDi QA",
            "tts": "Indic TTS",
        },
        "dataset_folder": "data/datasets",
        "requested": {
            "max_asr": args.max_asr,
            "max_tts": args.max_tts,
            "max_mt": args.max_mt,
            "max_qa": args.max_qa,
            "asr_langs": args.asr_langs,
            "tts_langs": args.tts_langs,
            "mt_pairs": args.mt_pairs,
        },
        "downloaded_rows": rows,
        "source_counts": {
            "asr_by_source": _count_by(asr_rows, "source"),
            "tts_by_source": _count_by(tts_rows, "source"),
            "mt_by_dataset": _count_by(mt_rows, "dataset"),
            "qa_by_dataset": _count_by(qa_rows, "dataset"),
        },
    }
    meta_path = Path("data/raw/download_metadata.json")
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download required datasets and save raw JSONL manifests.")
    parser.add_argument("--max-asr", type=int, default=2000, help="ASR rows for Common Voice + AI4Bharat.")
    parser.add_argument("--max-tts", type=int, default=2000, help="TTS rows for Indic TTS.")
    parser.add_argument("--max-mt", type=int, default=10000, help="MT rows for OPUS.")
    parser.add_argument("--max-qa", type=int, default=8000, help="QA rows for SQuAD + TyDi QA.")
    parser.add_argument(
        "--asr-langs",
        nargs="+",
        default=DEFAULT_ASR_LANGS,
        help="Common Voice language codes for ASR (example: hi ta te kn en).",
    )
    parser.add_argument(
        "--tts-langs",
        nargs="+",
        default=DEFAULT_TTS_LANGS,
        help="Language codes for Indic TTS fallback pulls from Common Voice.",
    )
    parser.add_argument(
        "--mt-pairs",
        nargs="+",
        default=DEFAULT_MT_PAIRS,
        help="OPUS-100 language pairs in src-tgt format (example: en-hi en-ta en-te en-kn).",
    )
    parser.add_argument(
        "--ai4bharat-asr-manifest",
        default="data/raw/asr/ai4bharat_asr.jsonl",
        help="Optional local AI4Bharat ASR manifest JSONL with audio_path,text.",
    )
    parser.add_argument(
        "--indic-tts-manifest",
        default="data/raw/tts/indic_tts.jsonl",
        help="Optional local Indic TTS manifest JSONL with audio_path,text.",
    )
    parser.add_argument(
        "--strict-required",
        action="store_true",
        help="Fail if required sources are not present (Common Voice + AI4Bharat + Indic TTS).",
    )
    args = parser.parse_args()

    _ensure_dirs()
    _write_fasttext_readme()

    try:
        asr_count = _save_asr_common_voice_ai4bharat(args.max_asr, args.asr_langs, args.ai4bharat_asr_manifest)
        mt_count = _save_mt_opus(args.max_mt, args.mt_pairs)
        qa_count = _save_qa_squad_tydi(args.max_qa)
        tts_count = _save_tts_indic(args.max_tts, args.tts_langs, args.indic_tts_manifest)
    except Exception as exc:
        raise SystemExit(f"Dataset download failed: {exc}") from exc

    _write_metadata({"asr": asr_count, "tts": tts_count, "mt": mt_count, "qa": qa_count}, args)

    if args.strict_required:
        asr_rows = read_jsonl("data/raw/asr/raw_asr.jsonl")
        tts_rows = read_jsonl("data/raw/tts/raw_tts.jsonl")
        asr_sources = {str(r.get("source", "")) for r in asr_rows}
        tts_sources = {str(r.get("source", "")) for r in tts_rows}
        missing: list[str] = []
        if "common_voice" not in asr_sources:
            missing.append("ASR Common Voice rows")
        if "ai4bharat" not in asr_sources:
            missing.append("ASR AI4Bharat rows (provide data/raw/asr/ai4bharat_asr.jsonl)")
        if "indic_tts" not in tts_sources:
            missing.append("TTS Indic TTS rows (provide data/raw/tts/indic_tts.jsonl)")
        if missing:
            raise SystemExit(
                "Strict required datasets check failed. Missing: " + ", ".join(missing)
            )

    print("Downloaded datasets:")
    print(f"- ASR (Common Voice + AI4Bharat): {asr_count} -> data/raw/asr/raw_asr.jsonl")
    print(f"- MT (OPUS): {mt_count} -> data/raw/mt/raw_mt.jsonl")
    print(f"- QA (SQuAD + TyDi QA): {qa_count} -> data/raw/qa/raw_qa.jsonl")
    print(f"- TTS (Indic TTS): {tts_count} -> data/raw/tts/raw_tts.jsonl")
    print("- Structured dataset folder: data/datasets")
    print("- Metadata: data/raw/download_metadata.json")
    print("Next: run scripts/02_prepare_data.py")


if __name__ == "__main__":
    main()
