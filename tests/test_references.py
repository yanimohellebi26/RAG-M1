"""Tests du retrait des références que rien ne permet de vérifier."""

import json
from pathlib import Path

import pytest

from rag_m1.agents.references import REMOVED, remove_unverified_references

RESULTS = Path(__file__).resolve().parents[1] / "evaluation" / "results" / "answers.json"


@pytest.mark.parametrize(
    "reference",
    [
        "https://arxiv.org/abs/2401.03456",
        "arXiv:2401.03456v2",
        "arXiv:cs/9601103",
        "doi: 10.2307/2033241",
        "https://doi.org/10.1016/0004-3702(75)90019-3",
        "https://ieeexplore.ieee.org/document/6133244",
    ],
)
def test_reference_from_memory_is_removed(reference):
    cleaned = remove_unverified_references(f"Voir {reference}. Puis la suite.", "Ma question")
    assert reference not in cleaned
    assert f"Voir {REMOVED}. Puis la suite." in cleaned
    assert "ne peut pas les vérifier" in cleaned


def test_markdown_link_keeps_its_label():
    answer = "Lis [le manuel](https://neo4j.com/docs/x) et [arXiv:2308.12456](https://arxiv.org/abs/2308.12456)."
    cleaned = remove_unverified_references(answer, "")
    assert cleaned.startswith(f"Lis le manuel {REMOVED} et {REMOVED}.")


def test_known_references_are_kept():
    answer = "Vu dans arXiv:1707.01873 et sur http://localhost:4200, rappel@5 de 0.9123."
    assert remove_unverified_references(answer, "Explique arXiv:1707.01873") == answer


@pytest.mark.skipif(not RESULTS.exists(), reason="absent de l'image Docker")
def test_published_answers_would_lose_their_false_references():
    rows = [r for r in json.loads(RESULTS.read_text("utf-8"))["rows"] if "reference_check" in r]
    assert rows
    for row in rows:
        for system in ("multi", "single"):
            cleaned = remove_unverified_references(row[system]["answer"], "")
            for problem in row["reference_check"][system]:
                assert "identifier" not in problem or problem["identifier"] not in cleaned
