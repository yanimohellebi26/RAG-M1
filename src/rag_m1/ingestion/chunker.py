"""Chunking intelligent des documents pour l'indexation."""

from __future__ import annotations

from dataclasses import dataclass

import structlog

from rag_m1.config import get_settings
from rag_m1.ingestion.loader import DocumentRecord

logger = structlog.get_logger(__name__)


@dataclass
class Chunk:
    """Chunk de texte prêt pour l'embedding."""

    text: str
    metadata: dict
    chunk_index: int


def split_text(
    text: str,
    chunk_size: int,
    chunk_overlap: int,
    separators: list[str] | None = None,
) -> list[str]:
    """Découpe un texte en chunks avec overlap, en respectant les séparateurs."""
    if separators is None:
        separators = ["\n\n", "\n", ". ", " "]

    if len(text) <= chunk_size:
        return [text]

    # Trouve le meilleur séparateur
    best_sep = " "
    for sep in separators:
        if sep in text:
            best_sep = sep
            break

    parts = text.split(best_sep)
    chunks: list[str] = []
    current: list[str] = []
    current_len = 0

    for part in parts:
        part_len = len(part) + len(best_sep)

        if current_len + part_len > chunk_size and current:
            chunk_text = best_sep.join(current).strip()
            if chunk_text:
                chunks.append(chunk_text)

            # Overlap: garde les derniers éléments
            overlap_parts: list[str] = []
            overlap_len = 0
            for p in reversed(current):
                if overlap_len + len(p) + len(best_sep) > chunk_overlap:
                    break
                overlap_parts.insert(0, p)
                overlap_len += len(p) + len(best_sep)

            current = overlap_parts
            current_len = overlap_len

        current.append(part)
        current_len += part_len

    if current:
        chunk_text = best_sep.join(current).strip()
        if chunk_text:
            chunks.append(chunk_text)

    return chunks


def chunk_document(record: DocumentRecord) -> list[Chunk]:
    """Découpe un DocumentRecord en Chunks avec métadonnées."""
    settings = get_settings()

    text_chunks = split_text(
        text=record.text,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )

    chunks: list[Chunk] = []
    for i, text in enumerate(text_chunks):
        metadata = {
            **record.metadata,
            "chunk_index": i,
            "total_chunks": len(text_chunks),
        }
        chunks.append(Chunk(text=text, metadata=metadata, chunk_index=i))

    return chunks


def chunk_all_documents(records: list[DocumentRecord]) -> list[Chunk]:
    """Découpe tous les documents en chunks."""
    all_chunks: list[Chunk] = []

    for record in records:
        doc_chunks = chunk_document(record)
        all_chunks.extend(doc_chunks)

    logger.info(
        "chunking_complete",
        total_documents=len(records),
        total_chunks=len(all_chunks),
    )
    return all_chunks
