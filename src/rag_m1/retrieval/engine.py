"""Moteur de retrieval complet: embedding → search → rerank."""

from __future__ import annotations

import structlog

from rag_m1.courses import match_course_by_query
from rag_m1.ingestion.embeddings import embed_query
from rag_m1.ingestion.vectorstore import search_similar
from rag_m1.retrieval.reranker import rerank

logger = structlog.get_logger(__name__)


def retrieve(
    query: str,
    top_k: int = 20,
    top_n: int | None = None,
    course_filter: str | None = None,
    doc_type_filter: str | None = None,
    auto_detect_course: bool = True,
) -> list[dict]:
    """Pipeline de retrieval complète.

    1. Détection automatique de la matière (optionnel)
    2. Embedding de la requête
    3. Recherche vectorielle dans Qdrant
    4. Reranking avec cross-encoder

    Args:
        query: Question de l'utilisateur.
        top_k: Nombre de candidats pour la recherche vectorielle.
        top_n: Nombre de résultats finaux après reranking.
        course_filter: Code matière pour filtrer (ex: 'ALGO').
        doc_type_filter: Type de document (cm, td, tp, exam, correction).
        auto_detect_course: Détecte automatiquement la matière depuis la requête.

    Returns:
        Liste de documents pertinents avec scores.
    """
    # Auto-détection de la matière si pas de filtre explicite
    detected_course = None
    if auto_detect_course and not course_filter:
        matches = match_course_by_query(query)
        if matches:
            detected_course = matches[0]
            logger.info("course_detected", course=detected_course.code, query=query)
            # On ne filtre pas strictement, mais on log la détection
            # Le reranker se chargera de prioriser les résultats pertinents

    # 1. Embedding de la requête
    query_embedding = embed_query(query)

    # 2. Recherche vectorielle
    candidates = search_similar(
        query_embedding=query_embedding,
        top_k=top_k,
        course_filter=course_filter,
        doc_type_filter=doc_type_filter,
    )

    if not candidates:
        logger.warning("no_candidates_found", query=query)
        return []

    logger.info("candidates_found", count=len(candidates))

    # 3. Reranking
    results = rerank(query=query, documents=candidates, top_n=top_n)

    logger.info(
        "retrieval_complete",
        query=query[:80],
        results=len(results),
        best_score=results[0]["rerank_score"] if results else 0,
    )

    return results


def format_context(results: list[dict], max_tokens: int = 3000) -> str:
    """Formate les résultats de retrieval en contexte pour le LLM.

    Args:
        results: Résultats du retrieval.
        max_tokens: Limite approximative de tokens (~4 chars/token).

    Returns:
        Contexte formaté prêt pour injection dans le prompt.
    """
    if not results:
        return "Aucun document pertinent trouvé dans les cours."

    context_parts: list[str] = []
    char_budget = max_tokens * 4  # Approximation

    for i, doc in enumerate(results, 1):
        header = (
            f"📄 Source {i}: [{doc['course_name']}] {doc['title']} "
            f"({doc['doc_type']}) — Score: {doc.get('rerank_score', doc.get('score', 0)):.3f}"
        )
        entry = f"{header}\n{doc['text']}\n"

        if len("\n---\n".join(context_parts + [entry])) > char_budget:
            break

        context_parts.append(entry)

    return "\n---\n".join(context_parts)
