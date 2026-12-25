"""Embeddings via sentence-transformers (BAAI/bge-m3)."""

from __future__ import annotations

import threading
from typing import TYPE_CHECKING

import structlog

from rag_m1.config import get_settings

if TYPE_CHECKING:
    import numpy as np
    from sentence_transformers import SentenceTransformer

logger = structlog.get_logger(__name__)

_model: SentenceTransformer | None = None
_loading = threading.Lock()  # une question pendant l'indexation ne charge pas le modèle deux fois


def get_embedding_model() -> SentenceTransformer:
    """Retourne le modèle d'embedding (singleton)."""
    global _model  # noqa: PLW0603
    with _loading:
        if _model is None:
            # Import différé : charge torch, inutile pour les commandes sans recherche.
            from sentence_transformers import SentenceTransformer

            settings = get_settings()
            logger.info("loading_embedding_model", model=settings.embedding_model)
            _model = SentenceTransformer(settings.embedding_model)
            logger.info("embedding_model_loaded", model=settings.embedding_model)
    return _model


def embed_texts(texts: list[str], batch_size: int = 32, show_progress: bool = True) -> list[list[float]]:
    """Encode une liste de textes en vecteurs."""
    model = get_embedding_model()
    embeddings: np.ndarray = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=show_progress,
        normalize_embeddings=True,
    )
    return embeddings.tolist()


def embed_query(query: str) -> list[float]:
    """Encode une requête utilisateur en vecteur."""
    model = get_embedding_model()
    embedding: np.ndarray = model.encode(
        [query],
        normalize_embeddings=True,
    )
    return embedding[0].tolist()
