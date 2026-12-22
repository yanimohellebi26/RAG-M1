"""Reranking avec cross-encoder (BAAI/bge-reranker-v2-m3)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import structlog

from rag_m1.config import get_settings

if TYPE_CHECKING:
    from sentence_transformers import CrossEncoder

logger = structlog.get_logger(__name__)

_reranker: CrossEncoder | None = None


def get_reranker() -> CrossEncoder:
    """Retourne le modèle de reranking (singleton)."""
    global _reranker  # noqa: PLW0603
    if _reranker is None:
        # Import différé : charge torch, inutile pour les commandes sans recherche.
        from sentence_transformers import CrossEncoder

        settings = get_settings()
        logger.info("loading_reranker", model=settings.reranker_model)
        _reranker = CrossEncoder(settings.reranker_model)
        logger.info("reranker_loaded", model=settings.reranker_model)
    return _reranker


def rerank(query: str, documents: list[dict], top_n: int | None = None) -> list[dict]:
    """Reranke les documents par pertinence avec un cross-encoder.

    Args:
        query: Question utilisateur.
        documents: Liste de dicts avec au minimum un champ 'text'.
        top_n: Nombre de résultats à garder (défaut: config).

    Returns:
        Documents réordonnés et filtrés, avec score de reranking ajouté.
    """
    settings = get_settings()
    top_n = top_n or settings.reranker_top_n

    if not documents:
        return []

    reranker = get_reranker()

    # Prépare les paires (query, document)
    pairs = [(query, doc["text"]) for doc in documents]

    # Score avec le cross-encoder
    scores = reranker.predict(pairs)

    # Associe les scores aux documents
    scored_docs = []
    for doc, score in zip(documents, scores):
        doc_copy = dict(doc)
        doc_copy["rerank_score"] = float(score)
        scored_docs.append(doc_copy)

    # Trie par score décroissant et garde les top_n
    scored_docs.sort(key=lambda x: x["rerank_score"], reverse=True)
    return scored_docs[:top_n]
