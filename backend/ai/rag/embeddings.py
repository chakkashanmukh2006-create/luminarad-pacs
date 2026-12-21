"""Embedding providers for local medical RAG with automatic TF-IDF fallback.

Default: local Hugging Face `BAAI/bge-small-en-v1.5` via `sentence-transformers`.
Fallback: local deterministic scikit-learn TF-IDF / n-gram vectorization
so RAG remains fully functional offline or if model weights cannot be loaded.
"""

from __future__ import annotations

import logging
import pickle
from abc import ABC, abstractmethod
from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np

logger = logging.getLogger("luminarad.rag.embeddings")

# Official BGE query prefix improves asymmetric retrieval quality
_BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class EmbeddingProviderBase(ABC):
    """Abstract interface for dense or sparse text embedding providers."""

    provider_name: str
    model_name: str
    dimension: int

    @abstractmethod
    def embed_documents(self, texts: Sequence[str]) -> List[List[float]]:
        """Embed a batch of document chunks into float vectors."""

    @abstractmethod
    def embed_query(self, query: str) -> List[float]:
        """Embed a single retrieval query into a float vector."""


class HuggingFaceEmbeddingProvider(EmbeddingProviderBase):
    """Local Hugging Face sentence-transformers embedding provider (no external data upload)."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-small-en-v1.5",
        *,
        local_files_only: bool = False,
        device: Optional[str] = None,
    ) -> None:
        from sentence_transformers import SentenceTransformer

        self.provider_name = "huggingface"
        self.model_name = model_name
        self.local_files_only = local_files_only

        kwargs: dict = {}
        if device:
            kwargs["device"] = device
        if local_files_only:
            kwargs["local_files_only"] = True

        logger.info("Loading local Hugging Face embedding model: %s", model_name)
        self._model = SentenceTransformer(model_name, **kwargs)
        if hasattr(self._model, "get_embedding_dimension"):
            self.dimension = int(self._model.get_embedding_dimension())
        else:
            self.dimension = int(self._model.get_sentence_embedding_dimension())
        self._use_bge_prefix = "bge-" in model_name.lower()

    def embed_documents(self, texts: Sequence[str]) -> List[List[float]]:
        if not texts:
            return []
        vectors = self._model.encode(
            list(texts),
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return [vec.astype(float).tolist() for vec in np.asarray(vectors)]

    def embed_query(self, query: str) -> List[float]:
        formatted = f"{_BGE_QUERY_PREFIX}{query}" if self._use_bge_prefix else query
        vector = self._model.encode(
            [formatted],
            normalize_embeddings=True,
            show_progress_bar=False,
        )[0]
        return np.asarray(vector, dtype=float).tolist()


class TfidfFallbackEmbeddingProvider(EmbeddingProviderBase):
    """Deterministic offline TF-IDF + keyword embedding fallback.

    Uses a fitted scikit-learn `TfidfVectorizer` (persisted optionally to disk)
    padded to a fixed dimension so incremental updates keep compatible vectors.
    If not yet fitted on a corpus, uses a stateless L2-normalized
    `HashingVectorizer` so queries still operate safely offline.
    """

    def __init__(
        self,
        *,
        dimension: int = 1024,
        state_path: Optional[Path | str] = None,
    ) -> None:
        from sklearn.feature_extraction.text import HashingVectorizer, TfidfVectorizer

        self.provider_name = "tfidf_fallback"
        self.model_name = f"sklearn-tfidf-ngram-{dimension}"
        self.dimension = dimension
        self.state_path = Path(state_path) if state_path else None
        self._vectorizer: Optional[TfidfVectorizer] = None
        self._hasher = HashingVectorizer(
            n_features=dimension,
            ngram_range=(1, 2),
            stop_words="english",
            alternate_sign=False,
            norm="l2",
            lowercase=True,
        )

        if self.state_path and self.state_path.exists():
            try:
                with self.state_path.open("rb") as f:
                    self._vectorizer = pickle.load(f)
                logger.info("Loaded persisted TF-IDF vectorizer from %s", self.state_path)
            except Exception as exc:
                logger.warning("Could not load TF-IDF state (%s); will refit on ingest.", exc)
                self._vectorizer = None

    def fit(self, corpus: Sequence[str]) -> None:
        """Fit TF-IDF vocabulary on the full knowledge-base corpus."""
        from sklearn.feature_extraction.text import TfidfVectorizer

        if not corpus:
            return
        vec = TfidfVectorizer(
            max_features=self.dimension,
            ngram_range=(1, 2),
            stop_words="english",
            sublinear_tf=True,
            lowercase=True,
        )
        vec.fit(list(corpus))
        self._vectorizer = vec
        if self.state_path:
            self.state_path.parent.mkdir(parents=True, exist_ok=True)
            with self.state_path.open("wb") as f:
                pickle.dump(vec, f)

    def _to_fixed_dense(self, texts: Sequence[str]) -> List[List[float]]:
        if self._vectorizer is not None:
            mat = self._vectorizer.transform(list(texts)).toarray()
        else:
            mat = self._hasher.transform(list(texts)).toarray()

        out: List[List[float]] = []
        for row in mat:
            vec = np.zeros(self.dimension, dtype=float)
            length = min(len(row), self.dimension)
            vec[:length] = row[:length]
            norm = float(np.linalg.norm(vec))
            if norm > 0.0:
                vec /= norm
            out.append(vec.tolist())
        return out

    def embed_documents(self, texts: Sequence[str]) -> List[List[float]]:
        if not texts:
            return []
        if self._vectorizer is None:
            self.fit(texts)
        return self._to_fixed_dense(texts)

    def embed_query(self, query: str) -> List[float]:
        return self._to_fixed_dense([query])[0]


def build_embedding_provider(
    *,
    provider: str = "huggingface",
    model_name: str = "BAAI/bge-small-en-v1.5",
    tfidf_state_path: Optional[Path | str] = None,
    local_files_only: bool = False,
) -> EmbeddingProviderBase:
    """Instantiate configured embedding provider with automatic TF-IDF fallback."""
    normalized = (provider or "huggingface").strip().lower()
    if normalized == "tfidf":
        return TfidfFallbackEmbeddingProvider(state_path=tfidf_state_path)

    if normalized == "huggingface":
        try:
            return HuggingFaceEmbeddingProvider(
                model_name=model_name,
                local_files_only=local_files_only,
            )
        except Exception as exc:
            logger.warning(
                "Hugging Face embedding model '%s' unavailable (%s). "
                "Falling back automatically to local TF-IDF embeddings.",
                model_name,
                exc,
            )
            return TfidfFallbackEmbeddingProvider(state_path=tfidf_state_path)

    raise ValueError(
        f"Unsupported embedding provider '{provider}'. Expected 'huggingface' or 'tfidf'."
    )
