"""Tests de l'accès à Qdrant, sur une vraie collection en mémoire."""

from rag_m1.ingestion.chunker import Chunk
from rag_m1.ingestion.vectorstore import (
    ensure_collection,
    get_collection_info,
    search_similar,
    upsert_chunks,
)


def make_chunk(text: str, course: str, doc_type: str) -> Chunk:
    return Chunk(
        text=text,
        chunk_index=0,
        metadata={
            "source": f"{course}/{doc_type}.pdf",
            "course_code": course,
            "course_name": course,
            "doc_type": doc_type,
            "title": text,
            "chunk_index": 0,
        },
    )


def index_three_chunks() -> None:
    ensure_collection()
    upsert_chunks(
        [
            make_chunk("Dijkstra", "ALGO", "cm"),
            make_chunk("Agrégation MongoDB", "SGD", "cm"),
            make_chunk("Exercices MongoDB", "SGD", "td"),
        ],
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.8, 0.6]],
    )


def test_search_returns_closest_first(qdrant):
    index_three_chunks()
    hits = search_similar([0.0, 1.0, 0.1], top_k=2)
    assert [h["text"] for h in hits] == ["Agrégation MongoDB", "Exercices MongoDB"]
    assert hits[0]["score"] > hits[1]["score"]
    assert hits[0]["source"] == "SGD/cm.pdf"


def test_search_filters_by_course_and_type(qdrant):
    index_three_chunks()
    query = [1.0, 0.0, 0.0]  # le plus proche sans filtre : Dijkstra
    assert search_similar(query)[0]["text"] == "Dijkstra"
    assert {h["course_code"] for h in search_similar(query, course_filter="SGD")} == {"SGD"}
    both = search_similar(query, course_filter="SGD", doc_type_filter="td")
    assert [h["text"] for h in both] == ["Exercices MongoDB"]


def test_collection_info(qdrant):
    assert get_collection_info()["status"] == "not_found"
    index_three_chunks()
    info = get_collection_info()
    assert info["status"] == "green"
    assert info["points_count"] == 3


def test_collection_info_unreachable(settings, monkeypatch):
    from rag_m1.ingestion import vectorstore

    def refuse():
        raise ConnectionError("connection refused")

    monkeypatch.setattr(vectorstore, "get_qdrant_client", refuse)
    assert get_collection_info()["status"] == "unreachable"
