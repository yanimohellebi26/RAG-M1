"""Tests pour le module ingestion (loader + chunker)."""

import pytest

from rag_m1.ingestion import pipeline
from rag_m1.ingestion.chunker import split_text
from rag_m1.ingestion.loader import DocumentRecord, classify_document


# ── Tests classify_document ──

def test_classify_cm():
    assert classify_document("CM1.pdf") == "cm"
    assert classify_document("M1_Algo_2026-1-42-CM1.pdf") == "cm"
    assert classify_document("Cours1-3.pdf") == "cm"
    assert classify_document("Ch1-Introduction.pdf") == "cm"


def test_classify_td():
    assert classify_document("TD1.pdf") == "td"
    assert classify_document("TD2_TypeScrypt_Angular.pdf") == "td"


def test_classify_tp():
    assert classify_document("TP1.pdf") == "tp"
    assert classify_document("TP3_routage_angular.pdf") == "tp"


def test_classify_exam():
    assert classify_document("examen_algo_janvier_2020.pdf") == "exam"
    assert classify_document("CT_mai2024_corrigé_RR.pdf") == "correction"
    assert classify_document("CC_2024_25.pdf") == "exam"


def test_classify_correction():
    assert classify_document("td_corrige-5-13-correctionTD1.pdf") == "correction"
    assert classify_document("cor1.txt") == "correction"
    assert classify_document("TD1-solution.pdf") == "correction"


def test_classify_project():
    assert classify_document("sujet_projet.pdf") == "project"


def test_classify_other():
    assert classify_document("data2.csv") == "other"
    assert classify_document("guide_rapport.pdf") == "other"


@pytest.mark.parametrize(
    "name",
    ["boite_a_moustaches.txt", "table_de_hachage.txt", "correlation_statistiques.txt",
     "regle_de_resolution.txt", "parcours_en_largeur.pdf", "http.txt", "examples.py"],
)
def test_classify_ignores_abbreviations_inside_words(name):
    assert classify_document(name) == "other"


@pytest.mark.parametrize(
    ("name", "doc_type"),
    [("CoursAlgo.pdf", "cm"), ("TDAngular.pdf", "td"), ("TDs_2024.pdf", "td"),
     ("projet/TP2/Main.java", "tp"), ("CC 2024.pdf", "exam"), ("Chapitre3.pdf", "cm")],
)
def test_classify_splits_joined_words(name, doc_type):
    assert classify_document(name) == doc_type


# ── Tests split_text ──

def test_split_text_short():
    """Un texte court ne devrait pas être découpé."""
    text = "Ceci est un texte court."
    chunks = split_text(text, chunk_size=100, chunk_overlap=10)
    assert len(chunks) == 1
    assert chunks[0] == text


def test_split_text_long():
    """Un texte long devrait être découpé."""
    text = "Paragraphe un. " * 50 + "\n\n" + "Paragraphe deux. " * 50
    chunks = split_text(text, chunk_size=200, chunk_overlap=30)
    assert len(chunks) > 1


def three_pages() -> str:
    """Trois pages de 50 lignes jointes comme par le chargeur PDF."""
    return "\n\n".join(
        f"[Page {p}]\n" + "\n".join(f"Page {p}, ligne {i} : texte du cours." for i in range(50))
        for p in (1, 2, 3)
    )


def shared_length(left: str, right: str) -> int:
    """Longueur de la plus longue fin de `left` qui est aussi le début de `right`."""
    longest = min(len(left), len(right))
    return next(n for n in range(longest, -1, -1) if left.endswith(right[:n]))


def test_split_text_respects_size_and_overlap():
    chunks = split_text(three_pages(), chunk_size=512, chunk_overlap=64)
    assert max(len(c) for c in chunks) <= 512
    assert len(chunks) < 20  # environ 5 600 caractères : pas d'émiettement
    for left, right in zip(chunks, chunks[1:]):
        assert 0 < shared_length(left, right) <= 64


def test_split_text_loses_nothing():
    text = three_pages()
    chunks = split_text(text, chunk_size=512, chunk_overlap=64)
    for line in text.splitlines():
        assert any(line in chunk for chunk in chunks)


def test_split_text_without_any_separator():
    chunks = split_text("a" * 1000, chunk_size=100, chunk_overlap=20)
    assert max(len(c) for c in chunks) <= 100
    assert len(chunks[0]) + sum(len(c) - 20 for c in chunks[1:]) == 1000


def test_split_text_rejects_overlap_larger_than_size():
    with pytest.raises(ValueError):
        split_text("texte", chunk_size=50, chunk_overlap=50)


# ── Réindexation ──

def test_reindexing_leaves_no_duplicate_nor_stale_chunk(qdrant, settings, monkeypatch, tmp_path):
    monkeypatch.setattr(pipeline, "embed_texts", lambda texts: [[1.0, 0.0, 0.0] for _ in texts])
    course = tmp_path / "Algo"
    course.mkdir()
    (course / "CM1.txt").write_text(three_pages(), encoding="utf-8")
    (course / "CM2.txt").write_text("Un cours très court.", encoding="utf-8")

    def count() -> int:
        return qdrant.count(settings.qdrant_collection).count

    first = pipeline.run_indexation(tmp_path)
    assert count() == first["points"] > 10

    pipeline.run_indexation(tmp_path)
    assert count() == first["points"]

    # Le document raccourcit : ses anciens passages disparaissent
    (course / "CM1.txt").write_text("Version courte.", encoding="utf-8")
    pipeline.run_indexation(tmp_path)
    points, _ = qdrant.scroll(settings.qdrant_collection)
    assert sorted(p.payload["source"] for p in points) == ["Algo/CM1.txt", "Algo/CM2.txt"]


# ── Tests DocumentRecord ──

def test_document_record_metadata():
    """Vérifie que les métadonnées sont correctement construites."""
    from rag_m1.courses import get_course_by_directory

    course = get_course_by_directory("Algo")
    assert course is not None

    record = DocumentRecord(
        text="Contenu du document",
        source_path="/path/to/CM1.pdf",
        course=course,
        doc_type="cm",
        title="CM1",
    )

    meta = record.metadata
    assert meta["course_code"] == "ALGO"
    assert meta["course_name"] == "Algorithmique & Programmation Fonctionnelle"
    assert meta["doc_type"] == "cm"
    assert meta["title"] == "CM1"
