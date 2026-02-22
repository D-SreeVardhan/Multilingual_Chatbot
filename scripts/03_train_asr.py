from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import sys
import argparse
import inspect

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from datasets import Dataset
import numpy as np
import soundfile as sf
import torch
from transformers import Seq2SeqTrainer, Seq2SeqTrainingArguments, WhisperForConditionalGeneration, WhisperProcessor

from src.utils.config import load_yaml
from src.utils.io import read_jsonl


class _OptimizerTrainCompatWrapper:
    """Wraps an optimizer so it has a no-op .train()/.eval() for older accelerate+transformers compat."""

    def __init__(self, optimizer: torch.optim.Optimizer) -> None:
        self._optimizer = optimizer

    def train(self) -> None:
        pass

    def eval(self) -> None:
        pass

    def __getattr__(self, name: str):
        return getattr(self._optimizer, name)


class ASRSeq2SeqTrainer(Seq2SeqTrainer):
    """Seq2SeqTrainer that patches optimizer.train() when missing (accelerate<0.34.2 compat)."""

    def training_step(self, model, inputs, num_items_in_batch=None):
        opt = self.optimizer
        if opt is not None:
            # Accelerate wraps the optimizer; its .train() calls inner .train() which AdamW lacks.
            if getattr(opt, "optimizer", None) is not None and not hasattr(opt.optimizer, "train"):
                opt.optimizer = _OptimizerTrainCompatWrapper(opt.optimizer)
            elif not hasattr(opt, "train"):
                self.optimizer = _OptimizerTrainCompatWrapper(opt)
        return super().training_step(model, inputs, num_items_in_batch)


@dataclass
class DataCollatorSpeechSeq2SeqWithPadding:
    processor: WhisperProcessor

    def __call__(self, features: list[dict]) -> dict:
        input_features = [{"input_features": feature["input_features"]} for feature in features]
        batch = self.processor.feature_extractor.pad(input_features, return_tensors="pt")

        label_features = [{"input_ids": feature["labels"]} for feature in features]
        labels_batch = self.processor.tokenizer.pad(label_features, return_tensors="pt")
        labels = labels_batch["input_ids"].masked_fill(labels_batch.attention_mask.ne(1), -100)

        bos = self.processor.tokenizer.bos_token_id
        if bos is not None and labels.shape[1] > 0 and (labels[:, 0] == bos).all().item():
            labels = labels[:, 1:]
        batch["labels"] = labels
        return batch


def _load_audio_mono(path: str, target_sr: int) -> np.ndarray:
    audio, sr = sf.read(path)
    if isinstance(audio, np.ndarray) and audio.ndim > 1:
        audio = audio.mean(axis=1)
    audio = np.asarray(audio, dtype=np.float32)
    if sr == target_sr:
        return audio
    if len(audio) == 0:
        return audio
    new_len = max(1, int(len(audio) * float(target_sr) / float(sr)))
    x_old = np.linspace(0.0, 1.0, num=len(audio), endpoint=False)
    x_new = np.linspace(0.0, 1.0, num=new_len, endpoint=False)
    return np.interp(x_new, x_old, audio).astype(np.float32)


def _build_dataset(
    rows: list[dict],
    sampling_rate: int,
    processor: WhisperProcessor,
    max_label_length: int = 448,
) -> Dataset:
    ds = Dataset.from_list(rows)

    def prepare(batch: dict) -> dict:
        audio_arr = _load_audio_mono(str(batch["audio_path"]), sampling_rate)
        batch["input_features"] = processor.feature_extractor(
            audio_arr, sampling_rate=sampling_rate
        ).input_features[0]
        batch["labels"] = processor.tokenizer(
            str(batch["text"]),
            truncation=True,
            max_length=max_label_length,
        ).input_ids
        return batch

    return ds.map(prepare, remove_columns=ds.column_names)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train ASR model.")
    parser.add_argument("--epochs", type=float, default=None, help="Override num_train_epochs from config.")
    args_cli = parser.parse_args()

    conf = load_yaml("configs/asr.yaml")
    train_rows = read_jsonl(conf["dataset"]["train_manifest"])
    val_rows = read_jsonl(conf["dataset"]["val_manifest"])

    train_rows = [r for r in train_rows if r.get("audio_path") and Path(str(r["audio_path"])).exists() and r.get("text")]
    val_rows = [r for r in val_rows if r.get("audio_path") and Path(str(r["audio_path"])).exists() and r.get("text")]

    if not train_rows or not val_rows:
        raise SystemExit(
            "ASR requires real audio files in manifests. Your current ASR manifests contain invalid audio paths. "
            "Re-run scripts/01_download_data.py for ASR/TTS and then scripts/02_prepare_data.py."
        )

    model_name = conf["model_name"]
    sampling_rate = int(conf.get("sampling_rate", 16000))

    processor = WhisperProcessor.from_pretrained(model_name, language=conf.get("language", "hi"), task=conf.get("task", "transcribe"))
    model = WhisperForConditionalGeneration.from_pretrained(model_name)

    model.generation_config.language = conf.get("language", "hi")
    model.generation_config.task = conf.get("task", "transcribe")
    model.generation_config.forced_decoder_ids = None

    max_label_length = int(conf.get("max_label_length", 448))
    train_ds = _build_dataset(train_rows, sampling_rate, processor, max_label_length=max_label_length)
    val_ds = _build_dataset(val_rows, sampling_rate, processor, max_label_length=max_label_length)

    output_dir = conf["output_dir"]
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    num_train_epochs = float(args_cli.epochs) if args_cli.epochs is not None else float(conf.get("num_train_epochs", 1))

    ta_kwargs = dict(
        output_dir=output_dir,
        learning_rate=float(conf.get("learning_rate", 1e-5)),
        per_device_train_batch_size=int(conf.get("batch_size", 4)),
        per_device_eval_batch_size=int(conf.get("batch_size", 4)),
        gradient_accumulation_steps=2,
        num_train_epochs=num_train_epochs,
        save_strategy="epoch",
        logging_steps=10,
        predict_with_generate=False,
        fp16=torch.cuda.is_available(),
        report_to=[],
    )
    sig = inspect.signature(Seq2SeqTrainingArguments.__init__)
    if "eval_strategy" in sig.parameters:
        ta_kwargs["eval_strategy"] = "epoch"
    else:
        ta_kwargs["evaluation_strategy"] = "epoch"
    args = Seq2SeqTrainingArguments(**ta_kwargs)

    trainer_kwargs = dict(
        args=args,
        model=model,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=DataCollatorSpeechSeq2SeqWithPadding(processor=processor),
    )
    trainer_sig = inspect.signature(Seq2SeqTrainer.__init__)
    if "tokenizer" in trainer_sig.parameters:
        trainer_kwargs["tokenizer"] = processor.tokenizer
    elif "processing_class" in trainer_sig.parameters:
        trainer_kwargs["processing_class"] = processor
    trainer = ASRSeq2SeqTrainer(**trainer_kwargs)
    trainer.train()

    trainer.save_model(output_dir)
    processor.save_pretrained(output_dir)
    print(f"ASR training complete. train={len(train_ds)} val={len(val_ds)} epochs={num_train_epochs}")
    print("Saved checkpoint:", output_dir)


if __name__ == "__main__":
    main()
