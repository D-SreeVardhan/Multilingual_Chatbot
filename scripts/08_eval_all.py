from __future__ import annotations

import shutil
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.config import load_yaml
from src.utils.io import read_jsonl
from src.utils.paths import resolve_path


def _eval_asr_wer() -> None:
    """Compute WER on ASR val set if jiwer and manifest exist."""
    conf = load_yaml("configs/asr.yaml")
    val_path = resolve_path(conf["dataset"]["val_manifest"])
    if not val_path.exists():
        print("ASR eval: skip (no val manifest)")
        return
    rows = read_jsonl(val_path)
    if not rows:
        print("ASR eval: skip (empty val manifest)")
        return
    try:
        import jiwer
    except ImportError:
        print("ASR eval: skip (install jiwer)")
        return
    if not shutil.which("ffmpeg"):
        print("ASR eval: skip (ffmpeg not found; install e.g. brew install ffmpeg)")
        return
    refs, hyps = [], []
    from src.asr.transcribe import ASRTranscriber
    model_path = resolve_path(conf.get("output_dir", "")) if conf.get("output_dir") else None
    runtime = str(model_path) if model_path and model_path.exists() else conf.get("runtime_model", "tiny")
    asr = ASRTranscriber(model_size_or_path=runtime, device="cpu")
    for r in rows[: min(50, len(rows))]:
        audio_path = r.get("audio_path")
        if not audio_path:
            continue
        ap = resolve_path(audio_path)
        if not ap.exists():
            continue
        refs.append((r.get("text") or "").strip())
        res = asr.transcribe(str(ap))
        hyps.append(res.text.strip())
    if not refs or len(refs) != len(hyps):
        print("ASR eval: skip (no valid pairs)")
        return
    wer = jiwer.wer(refs, hyps)
    print(f"ASR WER (n={len(refs)}): {wer:.4f}")


def _eval_mt_bleu() -> None:
    """Compute BLEU on MT val set if sacrebleu and manifest exist."""
    conf = load_yaml("configs/mt.yaml")
    val_path = resolve_path(conf["dataset"]["val_manifest"])
    if not val_path.exists():
        print("MT eval: skip (no val manifest)")
        return
    rows = read_jsonl(val_path)
    if not rows:
        print("MT eval: skip (empty val manifest)")
        return
    try:
        import sacrebleu
    except ImportError:
        print("MT eval: skip (install sacrebleu)")
        return
    from src.mt.translate import BilingualMT
    mt = BilingualMT(conf["model_name"], device="cpu")
    src_lang = conf.get("src_lang_default", "hin_Deva")
    tgt_lang = conf.get("tgt_lang", "eng_Latn")
    refs = [str(r.get("target", "")).strip() for r in rows[: min(100, len(rows))]]
    hyps = [mt.to_english(str(r.get("source", "")), src_lang) if tgt_lang == "eng_Latn" else mt.from_english(str(r.get("source", "")), tgt_lang) for r in rows[: min(100, len(rows))]]
    if not refs:
        print("MT eval: skip (no refs)")
        return
    bleu = sacrebleu.corpus_bleu(hyps, [refs])
    print(f"MT BLEU (n={len(refs)}): {bleu.score:.2f}")


def _eval_qa_em_f1() -> None:
    """Compute EM/F1 on QA reader val set if manifest exists."""
    conf = load_yaml("configs/qa.yaml")
    val_path = resolve_path(conf["reader"]["val_manifest"])
    if not val_path.exists():
        print("QA eval: skip (no val manifest)")
        return
    rows = read_jsonl(val_path)
    if not rows:
        print("QA eval: skip (empty val manifest)")
        return
    from src.qa.reader import QAReader
    reader = QAReader(conf["reader"]["model_name"], device=-1)
    correct = 0
    for r in rows[: min(50, len(rows))]:
        q = str(r.get("question", "")).strip()
        c = str(r.get("context", "")).strip()
        answers = r.get("answers", {}) or {}
        gold = (answers.get("text") or [""])[0] if isinstance(answers.get("text"), list) else ""
        if not q or not c:
            continue
        pred = reader.answer(q, c)
        if pred.strip().lower() == gold.strip().lower():
            correct += 1
    n = min(50, len(rows))
    em = correct / n if n else 0.0
    print(f"QA EM (n={n}): {em:.4f}")


def main() -> None:
    print("Evaluation (run from project root):")
    print("1) ASR: WER with jiwer")
    _eval_asr_wer()
    print("2) MT: BLEU with sacrebleu")
    _eval_mt_bleu()
    print("3) QA: EM on reader val")
    _eval_qa_em_f1()
    print("4) TTS: use MOS/intelligibility in separate study")
    print("5) End-to-end: answer correctness and latency (manual)")


if __name__ == "__main__":
    main()
