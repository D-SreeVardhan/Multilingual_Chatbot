Laptop-safe mode is active.

Recommended commands:
1) .\.venv\Scripts\python.exe scripts/09_run_demo.py --mic --interactive-lang --allow-fallback
2) If you want light refresh training:
   .\.venv\Scripts\python.exe scripts/04_train_mt.py --epochs 1
   .\.venv\Scripts\python.exe scripts/05_train_qa_retriever.py --epochs 1
   .\.venv\Scripts\python.exe scripts/06_train_qa_reader.py --epochs 1

For high accuracy, use cloud GPU training and copy checkpoints back.
