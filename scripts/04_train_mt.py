from __future__ import annotations

import os
from pathlib import Path
import sys
import argparse
import inspect

# Avoid MPS OOM on Apple Silicon (NLLB-600M is large). Use CPU for MT training.
if getattr(sys, "platform", "") == "darwin":
    os.environ["PYTORCH_MPS_DISABLE"] = "1"

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from datasets import Dataset
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, DataCollatorForSeq2Seq, Seq2SeqTrainer, Seq2SeqTrainingArguments

from src.utils.config import load_yaml
from src.utils.io import read_jsonl


LANG_HINTS = {
    "english": "eng_Latn",
    "french": "fra_Latn",
    "hindi": "hin_Deva",
}


def _infer_lang_code(text: str) -> str:
    lowered = text.lower()
    ascii_ratio = sum(1 for ch in text if ord(ch) < 128) / max(1, len(text))
    if ascii_ratio > 0.95:
        return LANG_HINTS["english"]
    if any(ch in lowered for ch in ["é", "è", "à", "ç", "ù", "â", "ê", "î", "ô", "û"]):
        return LANG_HINTS["french"]
    return LANG_HINTS["hindi"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Train MT model.")
    parser.add_argument("--epochs", type=float, default=None, help="Override num_train_epochs from config.")
    parser.add_argument("--max-steps", type=int, default=None, help="Stop after N steps (for testing).")
    args_cli = parser.parse_args()

    conf = load_yaml("configs/mt.yaml")
    train_rows = read_jsonl(conf["dataset"]["train_manifest"])
    val_rows = read_jsonl(conf["dataset"]["val_manifest"])

    if not train_rows or not val_rows:
        raise SystemExit("MT manifests are empty. Run scripts/02_prepare_data.py first.")

    model_name = conf["model_name"]
    src_lang = conf.get("src_lang_default") or _infer_lang_code(str(train_rows[0].get("source", "")))
    tgt_lang = conf.get("tgt_lang") or _infer_lang_code(str(train_rows[0].get("target", "")))

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    # Force CPU to avoid MPS OOM on Apple Silicon.
    model = model.to("cpu")

    # Keep NLLB tokens aligned with manifest language codes.
    if hasattr(tokenizer, "src_lang"):
        tokenizer.src_lang = src_lang
    if hasattr(tokenizer, "tgt_lang"):
        tokenizer.tgt_lang = tgt_lang

    max_src = int(conf.get("max_source_length", 256))
    max_tgt = int(conf.get("max_target_length", 256))

    def preprocess(batch: dict) -> dict:
        inputs = [str(x) for x in batch["source"]]
        targets = [str(x) for x in batch["target"]]
        model_inputs = tokenizer(inputs, truncation=True, max_length=max_src)
        labels = tokenizer(text_target=targets, truncation=True, max_length=max_tgt)
        model_inputs["labels"] = labels["input_ids"]
        return model_inputs

    train_ds = Dataset.from_list(train_rows).map(preprocess, batched=True, remove_columns=list(train_rows[0].keys()))
    val_ds = Dataset.from_list(val_rows).map(preprocess, batched=True, remove_columns=list(val_rows[0].keys()))

    collator = DataCollatorForSeq2Seq(tokenizer, model=model)

    output_dir = conf["output_dir"]
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    num_train_epochs = float(args_cli.epochs) if args_cli.epochs is not None else float(conf.get("num_train_epochs", 1))

    batch_size = int(conf.get("batch_size", 2))
    grad_accum = int(conf.get("gradient_accumulation_steps", 1))
    ta_kwargs = dict(
        output_dir=output_dir,
        learning_rate=float(conf.get("learning_rate", 2e-5)),
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=min(batch_size, 4),
        gradient_accumulation_steps=grad_accum,
        num_train_epochs=num_train_epochs,
        save_strategy="epoch",
        logging_steps=10,
        predict_with_generate=True,
        report_to=[],
        use_cpu=True,  # Avoid MPS OOM on Apple Silicon (NLLB-600M is large).
    )
    if args_cli.max_steps is not None:
        ta_kwargs["max_steps"] = args_cli.max_steps
    sig = inspect.signature(Seq2SeqTrainingArguments.__init__)
    if "eval_strategy" in sig.parameters:
        ta_kwargs["eval_strategy"] = "epoch"
    else:
        ta_kwargs["evaluation_strategy"] = "epoch"
    args = Seq2SeqTrainingArguments(**ta_kwargs)

    trainer_kwargs = dict(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=collator,
    )
    trainer_sig = inspect.signature(Seq2SeqTrainer.__init__)
    if "tokenizer" in trainer_sig.parameters:
        trainer_kwargs["tokenizer"] = tokenizer
    elif "processing_class" in trainer_sig.parameters:
        trainer_kwargs["processing_class"] = tokenizer
    trainer = Seq2SeqTrainer(**trainer_kwargs)
    trainer.train()
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)

    print(f"MT training complete. src_lang={src_lang}, tgt_lang={tgt_lang}, epochs={num_train_epochs}")
    print("Saved checkpoint:", output_dir)


if __name__ == "__main__":
    main()
