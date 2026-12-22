"""Chunking intelligent des documents pour l'indexation."""

from __future__ import annotations

from dataclasses import dataclass

import structlog

from rag_m1.config import get_settings
from rag_m1.ingestion.loader import DocumentRecord

logger = structlog.get_logger(__name__)

SEPARATORS = ("\n\n", "\n", ". ", " ")


@dataclass
class Chunk:
    """Chunk de texte prêt pour l'embedding."""

    text: str
    metadata: dict
    chunk_index: int


def _split_pieces(text: str, max_len: int, separators: tuple[str, ...]) -> list[str]:
    """Coupe un texte en morceaux d'au plus `max_len` caractères.

    Essaie les séparateurs du plus fort au plus faible, puis coupe net. Chaque
    séparateur reste à la fin de son morceau : la concaténation redonne le texte.
    """
    if len(text) <= max_len:
        return [text]
    if not separators:
        return [text[i : i + max_len] for i in range(0, len(text), max_len)]

    separator, weaker = separators[0], separators[1:]
    parts = text.split(separator)
    pieces: list[str] = []
    for i, part in enumerate(parts):
        if i < len(parts) - 1:
            part += separator
        if part:
            pieces.extend(_split_pieces(part, max_len, weaker))
    return pieces


def _overlap_start(text: str, start: int, overlap: int) -> int:
    """Début du recouvrement : au plus `overlap` caractères avant `start`, sur un mot entier."""
    begin = max(0, start - overlap)
    if begin == 0 or text[begin - 1].isspace():
        return begin
    for i in range(begin, start - 1):
        if text[i].isspace():
            return i + 1
    return begin  # un seul mot très long : on le coupe


def split_text(
    text: str,
    chunk_size: int,
    chunk_overlap: int,
    separators: tuple[str, ...] = SEPARATORS,
) -> list[str]:
    """Découpe un texte en passages d'au plus `chunk_size` caractères.

    Chaque passage reprend la fin du précédent (au plus `chunk_overlap` caractères).
    """
    if not 0 <= chunk_overlap < chunk_size:
        raise ValueError("chunk_overlap doit être positif ou nul et inférieur à chunk_size")
    if len(text) <= chunk_size:
        return [text]

    # La place du recouvrement est réservée, pour que le total ne dépasse pas chunk_size.
    max_len = chunk_size - chunk_overlap
    chunks: list[str] = []
    start = end = 0

    def flush() -> None:
        if text[start:end].strip():
            chunks.append(text[_overlap_start(text, start, chunk_overlap) : end].strip())

    for piece in _split_pieces(text, max_len, separators):
        if end - start + len(piece) > max_len:
            flush()
            start = end
        end += len(piece)
    flush()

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
