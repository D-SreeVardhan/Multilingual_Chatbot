from __future__ import annotations

import os
import sys

# Avoid MPS-related SIGSEGV on Apple Silicon (sentence-transformers + PyTorch MPS).
if getattr(sys, "platform", "") == "darwin":
    os.environ["PYTORCH_MPS_DISABLE"] = "1"

# Avoid fork-related segfaults on macOS when sentence_transformers/torch use multiprocessing.
try:
    import multiprocessing
    if hasattr(multiprocessing, "set_start_method"):
        multiprocessing.set_start_method("spawn", force=True)
except RuntimeError:
    pass

from pathlib import Path
import argparse

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.config import load_yaml
from src.utils.io import read_jsonl

import numpy as np
import torch
from sentence_transformers import InputExample, SentenceTransformer, losses
from torch.utils.data import DataLoader

# Force CPU default device (avoid MPS segfault during fit on Apple Silicon).
if getattr(sys, "platform", "") == "darwin" and hasattr(torch, "set_default_device"):
    torch.set_default_device("cpu")



def main() -> None:
    parser = argparse.ArgumentParser(description="Train QA retriever.")
    parser.add_argument("--epochs", type=int, default=None, help="Override retriever num_train_epochs from config.")
    # On Apple Silicon, sentence-transformers fit() can SIGSEGV; use this to skip training and only build the index.
    parser.add_argument(
        "--skip-training",
        action="store_true",
        help="Only save pretrained model and build FAISS index (no fine-tuning). Use on macOS to avoid segfault.",
    )
    args_cli = parser.parse_args()
    if getattr(sys, "platform", "") == "darwin" and not args_cli.skip_training:
        # Auto-skip training on macOS to avoid known sentence-transformers + MPS segfault.
        args_cli.skip_training = True
        print("QA Retriever: skipping training on macOS to avoid segfault (pretrained model + index only).", flush=True)

    conf = load_yaml("configs/qa.yaml")
    pairs = read_jsonl(conf["retriever"]["train_pairs"])
    corpus = read_jsonl(conf["retriever"]["corpus_path"])

    if not corpus:
        raise SystemExit("QA corpus is empty. Run scripts/02_prepare_data.py first.")
    if not args_cli.skip_training and not pairs:
        raise SystemExit("Retriever pairs are empty. Run scripts/02_prepare_data.py first.")

    model_name = conf["retriever"]["model_name"]
    output_dir = conf["retriever"]["output_dir"]
    index_path = conf["retriever"]["faiss_index_path"]
    batch_size = int(conf["retriever"].get("batch_size", 16))
    num_train_epochs = int(args_cli.epochs) if args_cli.epochs is not None else int(conf["retriever"].get("num_train_epochs", 1))

    device = "cpu"  # Avoid MPS segfault on Apple Silicon.
    model = SentenceTransformer(model_name, device=device)

    if not args_cli.skip_training:
        train_examples = [
            InputExample(texts=[str(r.get("query", "")), str(r.get("positive", ""))])
            for r in pairs
            if r.get("query") and r.get("positive")
        ]
        if not train_examples:
            raise SystemExit("No valid retriever training examples after filtering.")
        train_loader = DataLoader(train_examples, shuffle=True, batch_size=batch_size, num_workers=0)
        train_loss = losses.MultipleNegativesRankingLoss(model=model)
        model.fit(
            train_objectives=[(train_loader, train_loss)],
            epochs=num_train_epochs,
            warmup_steps=max(10, len(train_loader) // 10),
            show_progress_bar=True,
        )

    Path(output_dir).mkdir(parents=True, exist_ok=True)
    model.save(output_dir)

    corpus_texts = [str(r.get("context", "")) for r in corpus if r.get("context")]
    if hasattr(model, "to"):
        model.to(device)
    embeddings = model.encode(
        corpus_texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        device=device,
        batch_size=min(8, max(1, len(corpus_texts))),
        show_progress_bar=True,
    )
    # Import faiss only after encode to avoid init-order segfault on macOS with sentence_transformers.
    import faiss
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(np.array(embeddings, dtype=np.float32))
    Path(index_path).parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, index_path)

    if args_cli.skip_training:
        print("Retriever: skipped training (--skip-training); saved pretrained encoder and built FAISS index.")
    print(
        f"Retriever complete. corpus={len(corpus_texts)} "
        + (f"trained epochs={num_train_epochs}" if not args_cli.skip_training else "pretrained only")
    )
    print("Saved encoder:", output_dir)
    print("Saved FAISS index:", index_path)


if __name__ == "__main__":
    main()
