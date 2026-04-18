"""Tests pour le module ingestion (loader + chunker)."""

from pathlib import Path

from rag_m1.ingestion.chunker import Chunk, split_text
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


def test_split_text_overlap():
    """Les chunks devraient avoir un overlap."""
    sentences = [f"Phrase numéro {i}." for i in range(20)]
    text = " ".join(sentences)
    chunks = split_text(text, chunk_size=100, chunk_overlap=30)
    # Vérifier qu'il y a du contenu partagé entre chunks consécutifs
    if len(chunks) > 1:
        # Au moins un mot du premier chunk devrait apparaître dans le second
        words_first = set(chunks[0].split())
        words_second = set(chunks[1].split())
        assert len(words_first & words_second) > 0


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
