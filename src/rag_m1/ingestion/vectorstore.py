"""Interface avec Qdrant pour le stockage et la recherche vectorielle."""

from __future__ import annotations

import uuid

import structlog
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    FilterSelector,
    MatchAny,
    MatchValue,
    PointStruct,
    VectorParams,
)

from rag_m1.config import get_settings
from rag_m1.ingestion.chunker import Chunk

logger = structlog.get_logger(__name__)

_client: QdrantClient | None = None


def get_qdrant_client() -> QdrantClient:
    """Retourne le client Qdrant (singleton)."""
    global _client  # noqa: PLW0603
    if _client is None:
        settings = get_settings()
        _client = QdrantClient(
            host=settings.qdrant_host,
            port=settings.qdrant_port,
            api_key=settings.qdrant_api_key or None,
        )
        logger.info(
            "qdrant_connected",
            host=settings.qdrant_host,
            port=settings.qdrant_port,
        )
    return _client


def ensure_collection() -> None:
    """Crée la collection Qdrant si elle n'existe pas."""
    settings = get_settings()
    client = get_qdrant_client()
    collection_name = settings.qdrant_collection

    collections = [c.name for c in client.get_collections().collections]
    if collection_name not in collections:
        client.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(
                size=settings.embedding_dimension,
                distance=Distance.COSINE,
            ),
        )
        logger.info("collection_created", name=collection_name)
    else:
        logger.info("collection_exists", name=collection_name)


def point_id(source: str, chunk_index: int) -> str:
    """Identifiant stable d'un passage (Qdrant n'accepte que des UUID ou des entiers)."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"{source}#{chunk_index}"))


def upsert_chunks(chunks: list[Chunk], embeddings: list[list[float]]) -> int:
    """Remplace dans Qdrant tous les passages des documents fournis.

    Les anciens points de chaque source sont supprimés d'abord : si un document a
    raccourci, ses derniers passages resteraient sinon dans l'index.
    """
    settings = get_settings()
    client = get_qdrant_client()

    sources = sorted({chunk.metadata["source"] for chunk in chunks})
    client.delete(
        collection_name=settings.qdrant_collection,
        points_selector=FilterSelector(
            filter=Filter(must=[FieldCondition(key="source", match=MatchAny(any=sources))])
        ),
    )

    points = [
        PointStruct(
            id=point_id(chunk.metadata["source"], chunk.chunk_index),
            vector=embedding,
            payload={
                "text": chunk.text,
                **chunk.metadata,
            },
        )
        for chunk, embedding in zip(chunks, embeddings, strict=True)
    ]

    # Upsert par batches de 100
    batch_size = 100
    total = 0
    for i in range(0, len(points), batch_size):
        batch = points[i : i + batch_size]
        client.upsert(
            collection_name=settings.qdrant_collection,
            points=batch,
        )
        total += len(batch)
        logger.debug("upsert_batch", count=total, total=len(points))

    logger.info("upsert_complete", total_points=total)
    return total


def search_similar(
    query_embedding: list[float],
    top_k: int = 20,
    course_filter: str | None = None,
    doc_type_filter: str | None = None,
) -> list[dict]:
    """Recherche les chunks les plus similaires à une requête.

    Args:
        query_embedding: Vecteur de la requête.
        top_k: Nombre de résultats.
        course_filter: Filtre optionnel par code de matière.
        doc_type_filter: Filtre optionnel par type de document.

    Returns:
        Liste de dictionnaires avec text, score et metadata.
    """
    settings = get_settings()
    client = get_qdrant_client()

    # Construction du filtre
    conditions = []
    if course_filter:
        conditions.append(
            FieldCondition(key="course_code", match=MatchValue(value=course_filter))
        )
    if doc_type_filter:
        conditions.append(
            FieldCondition(key="doc_type", match=MatchValue(value=doc_type_filter))
        )

    query_filter = Filter(must=conditions) if conditions else None

    results = client.query_points(
        collection_name=settings.qdrant_collection,
        query=query_embedding,
        query_filter=query_filter,
        limit=top_k,
    ).points

    return [
        {
            "text": hit.payload.get("text", ""),
            "score": hit.score,
            "source": hit.payload.get("source", ""),
            "course_code": hit.payload.get("course_code", ""),
            "course_name": hit.payload.get("course_name", ""),
            "doc_type": hit.payload.get("doc_type", ""),
            "title": hit.payload.get("title", ""),
        }
        for hit in results
    ]


def get_collection_info() -> dict:
    """Retourne les informations sur la collection.

    `status` vaut "not_found" si la collection n'existe pas encore et
    "unreachable" si Qdrant ne répond pas : les deux cas appellent une action
    différente (indexer, ou démarrer Qdrant).
    """
    name = get_settings().qdrant_collection
    try:
        client = get_qdrant_client()
        if not client.collection_exists(name):
            return {"name": name, "status": "not_found"}
        info = client.get_collection(name)
    except Exception as e:
        logger.warning("qdrant_unreachable", error=str(e))
        return {"name": name, "status": "unreachable"}
    return {
        "name": name,
        "points_count": info.points_count,
        "status": info.status.value,
    }


def delete_collection() -> None:
    """Supprime la collection (pour réindexation complète)."""
    settings = get_settings()
    client = get_qdrant_client()
    client.delete_collection(settings.qdrant_collection)
    logger.info("collection_deleted", name=settings.qdrant_collection)
