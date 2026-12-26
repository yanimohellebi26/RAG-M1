"""Tests du passage de contexte aux agents et des sessions, LLM et recherche factices."""

import json

import pytest
from fastapi.testclient import TestClient

from rag_m1.agents import llm_client, orchestrator, rag_agent
from rag_m1.agents.orchestrator import InvalidRequestError, Orchestrator
from rag_m1.api import server
from rag_m1.api.sessions import SessionStore

PASSAGE = {
    "text": "Le parcours en largeur utilise une file.",
    "score": 0.5,
    "rerank_score": 0.9,
    "source": "Algo/CM1.txt",
    "course_code": "ALGO",
    "course_name": "Algorithmique",
    "doc_type": "cm",
    "title": "CM1",
}


class FakeLLM:
    """Répond au routeur par `routing`, aux agents par un numéro ; garde les messages reçus."""

    def __init__(self):
        self.routing = {"primary_agent": "rag", "needs_rag_context": True}
        self.routing_calls = 0
        self.agent_calls = []
        self.answer = None  # réponse imposée aux agents

    async def chat(self, messages, temperature=None, max_tokens=None):
        if messages[0]["content"] == orchestrator.ROUTING_PROMPT:
            self.routing_calls += 1
            content = json.dumps(self.routing)
        else:
            self.agent_calls.append(messages)
            content = self.answer or f"Réponse {len(self.agent_calls)}"
        return {"choices": [{"message": {"content": content}}]}

    async def close(self):
        pass


@pytest.fixture
def llm(monkeypatch):
    fake = FakeLLM()
    monkeypatch.setattr(llm_client, "_llm_client", fake)
    return fake


@pytest.fixture
def searches(monkeypatch):
    """Recherche factice : ne trouve que des passages ALGO et note chaque appel."""
    calls = []

    def fake_retrieve(query, top_k=20, course_filter=None, doc_type_filter=None):
        calls.append((course_filter, doc_type_filter))
        return [PASSAGE] if course_filter in (None, "ALGO") else []

    monkeypatch.setattr(orchestrator, "retrieve", fake_retrieve)
    monkeypatch.setattr(rag_agent, "retrieve", fake_retrieve)
    return calls


async def test_user_filter_beats_router(llm, searches):
    llm.routing.update(course_filter="ALGO", doc_type_filter="cm")
    response = await Orchestrator().process("Un CM sur les index", {"course_filter": "SGD"})
    assert searches[0] == ("SGD", "cm")
    assert response.metadata["filters"]["course"] == "SGD"


async def test_empty_search_drops_only_guessed_filters(llm, searches):
    llm.routing.update(course_filter="SGD", doc_type_filter="td")
    response = await Orchestrator().process("Parcours en largeur", {"doc_type_filter": "cm"})
    assert searches == [("SGD", "cm"), (None, "cm")]
    assert response.sources[0]["title"] == "CM1"


@pytest.mark.parametrize(
    ("query", "guessed", "searched"),
    [
        ("Fais une fiche sur les clauses de Horn", "cm", None),
        ("Que dit le CM sur les clauses de Horn ?", "cm", "cm"),
        ("Montre-moi les annales de réseaux", "exam", "exam"),
        ("Montre-moi l'examen de 2024", "exam", "exam"),
        ("Génère un exercice niveau examen sur la normalisation", "exam", None),
        ("Un problème comme celui qui pourrait tomber au partiel", "exam", None),
        ("La correction de l'exercice 3", "correction", "correction"),
        ("Fais la correction de mon code", "correction", None),
        ("Que demande le sujet du projet ?", "project", "project"),
        ("Mon projet Angular ne compile pas", "project", None),
        ("Corrige mon code", "correction", None),
        ("Le tri par tas", "other", None),
    ],
)
async def test_guessed_type_needs_the_question_to_name_it(llm, searches, query, guessed, searched):
    llm.routing.update(doc_type_filter=guessed)
    await Orchestrator().process(query)
    assert searches[0] == (None, searched)


async def test_user_filter_is_never_dropped(llm, searches):
    await Orchestrator().process("Parcours", {"course_filter": "SGD"})
    assert searches == [("SGD", None)]


@pytest.mark.parametrize("agent", ["rag", "notes", "exercises", "memory", "web", "research"])
async def test_requested_agent_gets_course_context(llm, searches, agent):
    response = await Orchestrator().process("Propose un exercice", agent=agent)
    assert response.agent_name == agent
    assert PASSAGE["text"] in llm.agent_calls[0][-1]["content"]
    assert response.sources[0]["course"] == "Algorithmique"
    assert llm.routing_calls == 0
    assert len(searches) == 1


async def test_one_search_for_all_agents(llm, searches):
    llm.routing.update(primary_agent="notes", supporting_agents=["rag", "exercises"])
    response = await Orchestrator().process("Fais-moi une fiche")
    assert len(searches) == 1
    assert len(llm.agent_calls) == 4  # trois agents, puis la synthèse
    assert response.metadata["supporting_agents"] == ["rag", "exercises"]


async def test_no_search_when_not_needed(llm, searches):
    llm.routing = {"primary_agent": "web", "needs_rag_context": False}
    await Orchestrator().process("Crée un composant")
    assert searches == []


async def test_history_keeps_question_not_passages(llm, searches):
    orchestrator_ = Orchestrator()
    await orchestrator_.process("Première question", agent="notes")
    await orchestrator_.process("Deuxième question", agent="notes")
    history = llm.agent_calls[1][1:-1]
    assert history == [
        {"role": "user", "content": "Première question"},
        {"role": "assistant", "content": "Réponse 1"},
    ]


@pytest.mark.parametrize("supporting", [[], ["rag"]])
async def test_research_gives_no_reference_from_memory(llm, searches, supporting):
    llm.routing.update(primary_agent="research", supporting_agents=supporting)
    llm.answer = "Lis arXiv:2401.03456 (https://arxiv.org/abs/2401.03456)."
    orchestrator_ = Orchestrator()
    response = await orchestrator_.process("Cherche des papers récents")
    assert "2401.03456" not in response.content
    assert "2401.03456" not in str(orchestrator_.agents["research"].conversation_history)
    system = llm.agent_calls[0][0]["content"]
    assert "Tu n'as aucun accès" in system
    assert "MCP" not in system


async def test_research_keeps_the_reference_of_the_question(llm, searches):
    llm.answer = "L'article arXiv:1707.01873 compare des protocoles."
    response = await Orchestrator().process("Explique arXiv:1707.01873", agent="research")
    assert response.content == llm.answer


async def test_unknown_values_are_refused(llm, searches):
    for context, agent in [({"course_filter": "MATHS"}, None), ({}, "cuisine")]:
        with pytest.raises(InvalidRequestError, match="Valeurs possibles"):
            await Orchestrator().process("question", context, agent=agent)
    await Orchestrator().process("question", {"course_filter": "algo"})
    assert searches == [("ALGO", None)]


# ── API ──


@pytest.fixture
def api(llm, searches, qdrant, monkeypatch):
    monkeypatch.setattr(server, "sessions", SessionStore())
    with TestClient(server.app) as client:
        yield client


def ask(api, query, session_id=None):
    response = api.post("/query", json={"query": query, "session_id": session_id})
    assert response.status_code == 200, response.text
    return response.json()


def test_api_sessions_do_not_share_messages(api, llm):
    ask(api, "Question secrète d'Alice", "alice")
    ask(api, "Question de Bob", "bob")
    assert "Alice" not in json.dumps(llm.agent_calls[1], ensure_ascii=False)

    ask(api, "Suite d'Alice", "alice")
    third = json.dumps(llm.agent_calls[2], ensure_ascii=False)
    assert "Question secrète d'Alice" in third
    assert "Bob" not in third


def test_api_gives_a_new_session_to_anonymous_clients(api, llm):
    first, second = ask(api, "Un"), ask(api, "Deux")
    assert first["session_id"] != second["session_id"]
    assert len(llm.agent_calls[1]) == 2  # message système et question, sans historique


def test_api_refuses_unknown_agent(api):
    response = api.post("/query", json={"query": "question", "agent": "cuisine"})
    assert response.status_code == 422
    assert "exercises" in response.json()["detail"]


def test_api_index_without_body_leaves_the_api_available(api, monkeypatch):
    calls, during = [], []

    def fake_indexation(**options):
        calls.append(options)
        during.append(api.get("/agents").status_code)  # bloquerait si l'API était figée
        during.append(api.post("/index").status_code)
        return {"documents": 1, "chunks": 2, "points": 2}

    monkeypatch.setattr(server, "run_indexation", fake_indexation)
    response = api.post("/index")
    assert response.status_code == 200, response.text
    assert during == [200, 409]
    api.post("/index", json={"force": True, "courses_dir": "/etc"})
    assert calls == [{"force": False}, {"force": True}]


def test_api_answers_only_local_pages(api, llm):
    for origin, code in [("https://evil.example", 403), ("null", 403), ("http://localhost:4200", 200)]:
        response = api.post("/query", json={"query": "question"}, headers={"Origin": origin})
        assert response.status_code == code
    assert response.headers["access-control-allow-origin"] == "http://localhost:4200"
    preflight = {"Origin": "http://localhost.evil.example", "Access-Control-Request-Method": "POST"}
    assert "access-control-allow-origin" not in api.options("/query", headers=preflight).headers


def test_api_listens_on_this_machine_only(settings):
    assert settings.api_host == "127.0.0.1"


def test_api_status(api):
    status = api.get("/status").json()
    assert status["status"] == "ready"
    assert len(status["agents"]) == 6
    assert status["collection"]["status"] == "not_found"


def test_session_store_is_bounded(llm):
    store = SessionStore(max_sessions=2)
    first = store.get("a")
    store.get("b")
    assert store.get("a") is first
    store.get("c")  # « b », la plus anciennement utilisée, est oubliée
    assert len(store) == 2
    assert store.get("a") is first
