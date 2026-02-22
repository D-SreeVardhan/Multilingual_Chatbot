from __future__ import annotations

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.config import load_yaml
from src.utils.io import read_jsonl
from src.utils.paths import resolve_path


def main() -> None:
    conf = load_yaml("configs/tts.yaml")
    train_manifest = str(resolve_path(conf["dataset"]["train_manifest"]))
    val_manifest = str(resolve_path(conf["dataset"]["val_manifest"]))
    train_rows = read_jsonl(train_manifest)
    val_rows = read_jsonl(val_manifest)

    Path(resolve_path(conf["output_dir"])).mkdir(parents=True, exist_ok=True)
    print(f"TTS train rows: {len(train_rows)} | val rows: {len(val_rows)}")
    print("TTS training is a no-op: pipeline uses pretrained MMS-TTS per language (see configs/tts.yaml).")
    print(f"Base model: {conf['model_name']}. For fine-tuning, implement training and save to: {conf['output_dir']}")


if __name__ == "__main__":
    main()
