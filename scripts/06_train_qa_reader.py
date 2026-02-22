from __future__ import annotations

import os
from pathlib import Path
import sys
import argparse
import inspect

# Avoid MPS OOM on Apple Silicon (roberta-base-squad2 + optimizer state).
if getattr(sys, "platform", "") == "darwin":
    os.environ["PYTORCH_MPS_DISABLE"] = "1"

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from datasets import Dataset
from transformers import AutoModelForQuestionAnswering, AutoTokenizer, DataCollatorWithPadding, Trainer, TrainingArguments

from src.utils.config import load_yaml
from src.utils.io import read_jsonl


def _preprocess_rows(rows: list[dict], tokenizer: AutoTokenizer) -> Dataset:
    max_length = 384
    features = {
        "input_ids": [],
        "attention_mask": [],
        "start_positions": [],
        "end_positions": [],
    }

    for row in rows:
        q = str(row.get("question", "")).strip()
        c = str(row.get("context", "")).strip()
        answers = row.get("answers", {})
        answer_texts = answers.get("text", [""])
        answer_starts = answers.get("answer_start", [0])
        if not q or not c:
            continue

        answer_text = str(answer_texts[0]) if answer_texts else ""
        answer_start = int(answer_starts[0]) if answer_starts else 0
        answer_end = answer_start + len(answer_text)

        encoded = tokenizer(
            q,
            c,
            truncation="only_second",
            max_length=max_length,
            return_offsets_mapping=True,
        )

        offsets = encoded.pop("offset_mapping")
        sequence_ids = encoded.sequence_ids()

        start_pos = 0
        end_pos = 0
        for i, (offset, seq_id) in enumerate(zip(offsets, sequence_ids)):
            if seq_id != 1:
                continue
            start_char, end_char = offset
            if start_char <= answer_start < end_char:
                start_pos = i
            if start_char < answer_end <= end_char:
                end_pos = i
                break

        features["input_ids"].append(encoded["input_ids"])
        features["attention_mask"].append(encoded["attention_mask"])
        features["start_positions"].append(start_pos)
        features["end_positions"].append(end_pos)

    return Dataset.from_dict(features)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train QA reader.")
    parser.add_argument("--epochs", type=float, default=None, help="Override reader num_train_epochs from config.")
    args_cli = parser.parse_args()

    conf = load_yaml("configs/qa.yaml")
    train_rows = read_jsonl(conf["reader"]["train_manifest"])
    val_rows = read_jsonl(conf["reader"]["val_manifest"])

    if not train_rows or not val_rows:
        raise SystemExit("Reader manifests are empty. Run scripts/02_prepare_data.py first.")

    model_name = conf["reader"]["model_name"]
    output_dir = conf["reader"]["output_dir"]

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForQuestionAnswering.from_pretrained(model_name)
    model = model.to("cpu")  # Avoid MPS OOM on Apple Silicon.

    train_ds = _preprocess_rows(train_rows, tokenizer)
    val_ds = _preprocess_rows(val_rows, tokenizer)

    num_train_epochs = float(args_cli.epochs) if args_cli.epochs is not None else float(conf["reader"].get("num_train_epochs", 1))

    ta_kwargs = dict(
        output_dir=output_dir,
        learning_rate=float(conf["reader"].get("learning_rate", 2e-5)),
        per_device_train_batch_size=int(conf["reader"].get("batch_size", 8)),
        per_device_eval_batch_size=int(conf["reader"].get("batch_size", 8)),
        num_train_epochs=num_train_epochs,
        save_strategy="epoch",
        logging_steps=10,
        report_to=[],
        use_cpu=True,  # Avoid MPS OOM on Apple Silicon.
    )
    sig = inspect.signature(TrainingArguments.__init__)
    if "eval_strategy" in sig.parameters:
        ta_kwargs["eval_strategy"] = "epoch"
    else:
        ta_kwargs["evaluation_strategy"] = "epoch"
    args = TrainingArguments(**ta_kwargs)

    trainer_kwargs = dict(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=DataCollatorWithPadding(tokenizer),
    )
    trainer_sig = inspect.signature(Trainer.__init__)
    if "tokenizer" in trainer_sig.parameters:
        trainer_kwargs["tokenizer"] = tokenizer
    elif "processing_class" in trainer_sig.parameters:
        trainer_kwargs["processing_class"] = tokenizer
    trainer = Trainer(**trainer_kwargs)
    trainer.train()

    Path(output_dir).mkdir(parents=True, exist_ok=True)
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)

    print(f"QA reader training complete. train={len(train_ds)} val={len(val_ds)} epochs={num_train_epochs}")
    print("Saved checkpoint:", output_dir)


if __name__ == "__main__":
    main()
