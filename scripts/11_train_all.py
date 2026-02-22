from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys
import time


TRAIN_ORDER = [
    ("ASR", "scripts/03_train_asr.py"),
    ("MT", "scripts/04_train_mt.py"),
    ("QA Retriever", "scripts/05_train_qa_retriever.py"),
    ("QA Reader", "scripts/06_train_qa_reader.py"),
    ("TTS", "scripts/07_train_tts.py"),
]

BAR_LEN = 20


def _progress_bar(current: int, total: int, done: bool = False) -> str:
    """Return a status bar string like [=========>     ] 2/5"""
    if total <= 0:
        return "[ 0/0 ]"
    filled = BAR_LEN if done or current >= total else int(BAR_LEN * current / total)
    arrow = 1 if 0 < current < total and filled < BAR_LEN else 0
    rest = BAR_LEN - filled - arrow
    bar = "=" * filled + ">" * arrow + " " * max(0, rest)
    return f"[{bar}] {current}/{total}"


def _run_stage(
    name: str,
    script: str,
    step: int,
    total: int,
    epochs: str | int | float | None = None,
    env_extra: dict | None = None,
) -> None:
    print(f"\n{_progress_bar(step - 1, total)} {name}: START ({script})")
    print("=" * (BAR_LEN + 20))
    start = time.time()
    cmd = [sys.executable, "-u", script]
    if epochs is not None:
        cmd.extend(["--epochs", str(epochs)])
    env = None
    if env_extra:
        import os
        env = {**os.environ, **env_extra}
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line.rstrip())
    rc = proc.wait()
    elapsed = time.time() - start
    if rc != 0:
        raise SystemExit(f"{name} failed with exit code {rc} after {elapsed:.1f}s")
    print("=" * (BAR_LEN + 20))
    print(f"{_progress_bar(step, total, done=(step == total))} {name}: DONE in {elapsed:.1f}s\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full training pipeline with visible console logs.")
    parser.add_argument(
        "--skip",
        nargs="*",
        default=[],
        help="Stage names to skip (choices: asr mt qa_retriever qa_reader tts).",
    )
    parser.add_argument("--asr-epochs", type=float, default=None, help="Override ASR epochs.")
    parser.add_argument("--mt-epochs", type=float, default=None, help="Override MT epochs.")
    parser.add_argument("--qa-retriever-epochs", type=int, default=None, help="Override QA retriever epochs.")
    parser.add_argument("--qa-reader-epochs", type=float, default=None, help="Override QA reader epochs.")
    args = parser.parse_args()

    skip = {s.lower().strip() for s in args.skip}
    stage_map = {
        "asr": "ASR",
        "mt": "MT",
        "qa_retriever": "QA Retriever",
        "qa_reader": "QA Reader",
        "tts": "TTS",
    }
    skip_names = {stage_map[s] for s in skip if s in stage_map}

    stage_epochs = {
        "ASR": args.asr_epochs,
        "MT": args.mt_epochs,
        "QA Retriever": args.qa_retriever_epochs,
        "QA Reader": args.qa_reader_epochs,
        "TTS": None,
    }

    total = len(TRAIN_ORDER)
    step = 0
    print("Training pipeline start.")
    print(f"Steps: {' -> '.join(name for name, _ in TRAIN_ORDER)}")
    print(f"Status bar: [{_progress_bar(0, total)}] (progress)\n")
    for name, script in TRAIN_ORDER:
        if name in skip_names:
            print(f"Skipping {name}")
            continue
        step += 1
        env_extra = {"PYTORCH_MPS_DISABLE": "1"} if name in ("MT", "QA Retriever", "QA Reader") else None
        _run_stage(
            name,
            script,
            step=step,
            total=total,
            epochs=stage_epochs.get(name),
            env_extra=env_extra,
        )
    print("Training pipeline complete.")


if __name__ == "__main__":
    main()
