"""Tests de l'évaluation : jeu de requêtes, mesures, et étape de recherche sans modèle."""

import argparse
import json
import threading
from collections import Counter
from http.server import HTTPServer

import pytest

# L'image Docker ne contient que src/ : ces tests n'y ont pas d'objet
pytest.importorskip("evaluation")

from evaluation import metrics, run, serve_models  # noqa: E402
from rag_m1.agents.orchestrator import COURSE_CODES, DOC_TYPE_WORDS  # noqa: E402
from rag_m1.ingestion import embeddings, vectorstore  # noqa: E402
from rag_m1.retrieval import reranker  # noqa: E402


def test_requests_are_balanced_and_valid():
    requests = run.load_requests(None)
    assert len(requests) >= 60
    assert len({r["id"] for r in requests}) == len({r["request"] for r in requests}) == len(requests)
    assert set(Counter(r["agent"] for r in requests)) == set(metrics.AGENTS)
    assert len(set(Counter(r["agent"] for r in requests).values())) == 1
    assert {r["course"] for r in requests} <= COURSE_CODES
    assert {r["wording"] for r in requests} == {"direct", "indirect"}


def test_type_requests_are_valid():
    items = json.loads(run.TYPE_REQUESTS_FILE.read_text(encoding="utf-8"))
    assert len({i["id"] for i in items}) == len({i["request"] for i in items}) == len(items)
    assert {i["doc_type"] for i in items} == set(DOC_TYPE_WORDS) | {None}


@pytest.mark.parametrize(
    ("request_", "agent"),
    [
        ("Fais une fiche sur Prolog", "notes"),
        ("Corrige mon code", "exercises"),
        ("Un quiz sur le DNS", "memory"),
        ("Écris un composant Angular", "web"),
        ("Cherche des papers sur MapReduce", "research"),
        ("Qu'est-ce qu'un tas binaire ?", "rag"),
    ],
)
def test_keyword_rule(request_, agent):
    assert metrics.keyword_agent(request_) == agent


def test_wilson_interval():
    low, high = metrics.wilson_interval(50, 100)
    assert (round(low, 3), round(high, 3)) == (0.404, 0.596)
    assert metrics.wilson_interval(10, 10)[0] < 0.8  # 10 sur 10 ne prouve pas 100 %


def test_bootstrap_interval_contains_mean_and_is_stable():
    values = [1.0] * 30 + [-1.0] * 10
    low, high = metrics.bootstrap_interval(values)
    assert low < 0.5 < high
    assert (low, high) == metrics.bootstrap_interval(values)


def test_confusion_matrix_rows_are_expected_agents():
    matrix = metrics.confusion_matrix(["rag", "rag", "web"], ["rag", "notes", "web"])
    assert matrix[0][:2] == [1, 1]
    assert matrix[4][4] == 1


def test_covers_passage():
    passage = "Un index sur plusieurs colonnes peut être utilisé partiellement."
    assert metrics.covers_passage(f"Avant. {passage.replace(' ', chr(10))} Après.", passage)
    assert metrics.covers_passage(passage[:40], passage)
    assert not metrics.covers_passage(passage[:20], passage)


@pytest.mark.parametrize(
    ("first", "swapped", "winner"),
    [
        ("1", "2", "multi"),
        ("2", "1", "single"),
        ("1", "1", "tie"),  # le juge préfère la première réponse, quelle qu'elle soit
        ("1", "tie", "tie"),
    ],
)
def test_combine_verdicts(first, swapped, winner):
    assert metrics.combine_verdicts(first, swapped) == winner


def test_remote_models_give_the_same_results(settings, monkeypatch):
    """Un modèle servi par HTTP répond comme le même modèle chargé sur place."""
    settings.embedding_dimension = 64
    for module, name in [(embeddings, "_model"), (reranker, "_reranker")]:
        monkeypatch.setattr(module, name, None)
    run.use_lexical_models()
    encoder, scorer = embeddings._model, reranker._reranker
    texts = [f"passage numéro {n} sur les graphes" for n in range(300)]  # plus d'un envoi
    pairs = [("les graphes", texts[0]), ("Prolog", texts[1])]

    routes = {
        "/encode": lambda batch: encoder.encode(batch).tolist(),
        "/predict": scorer.predict,
    }
    monkeypatch.setattr(serve_models, "ROUTES", routes)
    server = HTTPServer(("127.0.0.1", 0), serve_models.Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        run.use_remote_models(f"http://127.0.0.1:{server.server_port}")
        assert embeddings.embed_texts(texts) == encoder.encode(texts)
        assert embeddings.embed_query(texts[0]) == encoder.encode(texts[:1])[0]
        assert reranker._reranker.predict(pairs) == scorer.predict(pairs)
    finally:
        server.shutdown()
        server.server_close()


def test_retrieval_step(settings, monkeypatch, tmp_path):
    """L'étape complète sur un mini-corpus, avec le sac de mots à la place des modèles BGE."""
    settings.embedding_dimension = 256
    for module, name in [(embeddings, "_model"), (reranker, "_reranker"), (vectorstore, "_client")]:
        monkeypatch.setattr(module, name, None)  # restaurés après le test

    passage = "Le tas binaire sert à programmer une file de priorité efficace."
    corpus = tmp_path / "evaluation"
    (corpus / "corpus" / "Algo").mkdir(parents=True)
    (corpus / "questions").mkdir()
    (corpus / "corpus" / "Algo" / "tas.txt").write_text(f"Introduction. {passage}", "utf-8")
    (corpus / "corpus" / "Algo" / "tri.txt").write_text("Le tri fusion divise le tableau.", "utf-8")
    source = {"file": "Algo/tas.txt", "passage": passage}
    (corpus / "questions" / "Algo.json").write_text(
        json.dumps([
            {"id": "q1", "question": "À quoi sert un tas binaire ?", "answerable": True,
             "source": source},
            {"id": "q2", "question": "Sans réponse ?", "answerable": False},
        ]),
        "utf-8",
    )

    run.use_lexical_models()
    run.run_retrieval(argparse.Namespace(corpus=corpus, limit=None), tmp_path)
    result = json.loads((tmp_path / "retrieval.json").read_text("utf-8"))
    assert [row["id"] for row in result["rows"]] == ["q1"]
    assert result["rows"][0]["vector_rank"] == 1
    assert result["reachable"] == 1
