from __future__ import annotations

from pathlib import Path


class LanguageIdentifier:
    def __init__(self, model_path: str) -> None:
        self.model = None
        path_obj = Path(model_path)
        if not path_obj.exists():
            return
        try:
            import fasttext

            self.model = fasttext.load_model(str(path_obj))
        except Exception:
            self.model = None

    def predict(self, text: str) -> tuple[str, float]:
        if self.model is None:
            ascii_ratio = sum(1 for ch in text if ord(ch) < 128) / max(len(text), 1)
            return ("en", 0.51) if ascii_ratio > 0.7 else ("hi", 0.51)
        try:
            labels, probs = self.model.predict(text, k=1)
            label = labels[0].replace("__label__", "")
            return label, float(probs[0])
        except Exception:
            # Handles runtime issues such as fastText + NumPy 2 incompatibility.
            ascii_ratio = sum(1 for ch in text if ord(ch) < 128) / max(len(text), 1)
            return ("en", 0.51) if ascii_ratio > 0.7 else ("hi", 0.51)
