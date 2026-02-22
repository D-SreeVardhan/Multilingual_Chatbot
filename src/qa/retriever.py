from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass
class RetrievedContext:
    text: str
    score: float


class DenseRetriever:
    def __init__(
        self,
        encoder_name: str,
        corpus: list[str],
        *,
        encoder_path: str | None = None,
        faiss_index_path: str | None = None,
    ) -> None:
        self.corpus = corpus
        self.encoder = None
        self.index = None
        self._np = None

        index_path = Path(faiss_index_path) if faiss_index_path else None
        load_prebuilt = index_path is not None and index_path.exists()

        try:
            import faiss
            import numpy as np
            from sentence_transformers import SentenceTransformer

            self._np = np
            if load_prebuilt:
                self.index = faiss.read_index(str(index_path))
                encoder_load_path = encoder_path if encoder_path and Path(encoder_path).exists() else encoder_name
                self.encoder = SentenceTransformer(encoder_load_path)
            else:
                self.encoder = SentenceTransformer(encoder_name)
                embeddings = self.encoder.encode(corpus, convert_to_numpy=True, normalize_embeddings=True)
                self.index = faiss.IndexFlatIP(embeddings.shape[1])
                self.index.add(np.array(embeddings, dtype=np.float32))
        except Exception:
            self.encoder = None
            self.index = None
            self._np = None

    def search(self, query: str, top_k: int = 5) -> list[RetrievedContext]:
        if self.encoder is None or self.index is None or self._np is None:
            q_tokens = set(query.lower().split())
            scored: list[RetrievedContext] = []
            for text in self.corpus:
                t_tokens = set(text.lower().split())
                overlap = len(q_tokens.intersection(t_tokens))
                scored.append(RetrievedContext(text=text, score=float(overlap)))
            scored.sort(key=lambda x: x.score, reverse=True)
            return scored[:top_k]
        q = self.encoder.encode([query], convert_to_numpy=True, normalize_embeddings=True)
        scores, indices = self.index.search(self._np.array(q, dtype=self._np.float32), top_k)
        out: list[RetrievedContext] = []
        for score, idx in zip(scores[0], indices[0]):
            if 0 <= idx < len(self.corpus):
                out.append(RetrievedContext(text=self.corpus[idx], score=float(score)))
        return out
