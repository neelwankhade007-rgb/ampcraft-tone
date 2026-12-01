from __future__ import annotations

import os
from typing import TYPE_CHECKING

from tone_engine.config import Config

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer


class Embedder:
    def __init__(self, model_name: str | None = None):
        self.model_name = model_name or Config.EMBEDDING_MODEL
        self._model: SentenceTransformer | None = None

    def _get_model(self) -> SentenceTransformer:
        if self._model is None:
            Config.HF_CACHE_DIR.mkdir(parents=True, exist_ok=True)
            os.environ.setdefault("HF_HOME", str(Config.HF_CACHE_DIR))
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(
                self.model_name,
                cache_folder=str(Config.HF_CACHE_DIR),
            )
        return self._model

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        model = self._get_model()
        vectors = model.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return vectors.tolist()

    def embed_query(self, query: str) -> list[float]:
        if not query or not query.strip():
            raise ValueError("Query must not be empty.")
        return self.embed_texts([query.strip()])[0]