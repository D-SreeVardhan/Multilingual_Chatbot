from __future__ import annotations


class QAReader:
    def __init__(self, model_name: str, device: int = -1) -> None:
        self.pipe = None
        try:
            from transformers import pipeline

            self.pipe = pipeline("question-answering", model=model_name, tokenizer=model_name, device=device)
        except Exception:
            self.pipe = None

    def answer(self, question: str, context: str) -> str:
        if self.pipe is None:
            sentences = [s.strip() for s in context.split(".") if s.strip()]
            if not sentences:
                return "No answer found."
            q_tokens = set(question.lower().split())
            best = max(sentences, key=lambda s: len(q_tokens.intersection(set(s.lower().split()))))
            return best
        result = self.pipe(question=question, context=context)
        return str(result.get("answer", "")).strip()
