"""Pipeline complète d'indexation: load → chunk → embed → store."""

from __future__ import annotations

from pathlib import Path

import structlog

from rag_m1.config import get_settings
from rag_m1.ingestion.chunker import chunk_all_documents
from rag_m1.ingestion.embeddings import embed_texts
from rag_m1.ingestion.loader import load_all_courses
from rag_m1.ingestion.vectorstore import ensure_collection, upsert_chunks

logger = structlog.get_logger(__name__)


def run_indexation(courses_dir: Path | None = None, force: bool = False) -> dict:
    """Exécute la pipeline complète d'indexation.

    Args:
        courses_dir: Répertoire racine des cours (défaut: depuis config).
        force: Si True, supprime et recrée la collection.

    Returns:
        Statistiques d'indexation.
    """
    settings = get_settings()
    root = courses_dir or settings.courses_dir

    logger.info("indexation_start", courses_dir=str(root))

    if force:
        from rag_m1.ingestion.vectorstore import delete_collection

        try:
            delete_collection()
        except Exception:
            pass  # Collection n'existait pas

    # 1. Charger les documents
    logger.info("step_1_loading_documents")
    records = load_all_courses(root)
    if not records:
        logger.warning("no_documents_found")
        return {"documents": 0, "chunks": 0, "points": 0}

    # Avant les embeddings, qui sont longs : échoue tout de suite si Qdrant est éteint
    ensure_collection()

    # 2. Découper en chunks
    logger.info("step_2_chunking")
    chunks = chunk_all_documents(records)

    # 3. Générer les embeddings
    logger.info("step_3_embedding", total_chunks=len(chunks))
    texts = [c.text for c in chunks]
    embeddings = embed_texts(texts)

    # 4. Stocker dans Qdrant
    logger.info("step_4_storing")
    points_count = upsert_chunks(chunks, embeddings)

    stats = {
        "documents": len(records),
        "chunks": len(chunks),
        "points": points_count,
    }
    logger.info("indexation_complete", **stats)
    return stats
