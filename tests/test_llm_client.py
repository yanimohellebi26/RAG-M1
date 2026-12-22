"""Tests du client LLM : réponses HTTP simulées, SDK Copilot remplacé par une doublure."""

import json
import sys
from types import SimpleNamespace

import httpx
import pytest

from rag_m1.agents import llm_client
from rag_m1.agents.llm_client import LLMClient, LLMError, resolve_provider
from rag_m1.agents.orchestrator import Orchestrator
from rag_m1.config import Settings

VERTEX = {"vertex_api_key": "fake-key", "vertex_project": "demo"}


def make_client(responses, **settings):
    """Client dont le serveur renvoie `responses` dans l'ordre ; garde les requêtes reçues."""
    requests = []
    queue = list(responses)

    def handler(request):
        requests.append(request)
        status, content = queue.pop(0)
        if status != 200:
            return httpx.Response(status, text=content)
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

    client = LLMClient(Settings(_env_file=None, **settings), httpx.MockTransport(handler))
    return client, requests


@pytest.fixture(autouse=True)
def no_wait(monkeypatch):
    async def instant(_seconds):
        return None

    monkeypatch.setattr(llm_client.asyncio, "sleep", instant)


def test_provider_choice():
    def provider(**settings):
        return resolve_provider(Settings(_env_file=None, **settings))

    assert provider() == "copilot"
    assert provider(openai_api_key="k") == "openai"
    assert provider(openai_api_key="k", **VERTEX) == "vertex"
    assert provider(openai_api_key="k", llm_provider="openai", **VERTEX) == "openai"
    with pytest.raises(LLMError, match="OPENAI_API_KEY"):
        provider(llm_provider="openai")


async def test_vertex_request():
    client, requests = make_client([(200, "Bonjour")], **VERTEX)
    assert await client.generate("système", "question", temperature=0.0) == "Bonjour"

    request = requests[0]
    body = json.loads(request.content)
    assert request.url.host == "aiplatform.googleapis.com"
    assert request.url.path == (
        "/v1/projects/demo/locations/global/endpoints/openapi/chat/completions"
    )
    assert request.headers["x-goog-api-key"] == "fake-key"
    assert body["model"] == "google/gemini-3.5-flash"
    assert body["temperature"] == 0.0  # 0.0 ne doit pas être pris pour « non fourni »
    assert body["max_tokens"] == 4096
    assert [m["role"] for m in body["messages"]] == ["system", "user"]


async def test_openai_request_uses_configured_defaults():
    client, requests = make_client(
        [(200, "ok")],
        openai_api_key="fake-key",
        openai_base_url="http://localhost:1234/v1/",
        llm_model="mon-modele",
        llm_temperature=0.7,
    )
    await client.chat([{"role": "user", "content": "question"}])

    body = json.loads(requests[0].content)
    assert str(requests[0].url) == "http://localhost:1234/v1/chat/completions"
    assert requests[0].headers["authorization"] == "Bearer fake-key"
    assert body["model"] == "mon-modele"
    assert body["temperature"] == 0.7
    assert "reasoning_effort" not in body


async def test_retries_then_succeeds():
    client, requests = make_client([(429, "quota"), (503, "down"), (200, "ok")], **VERTEX)
    assert await client.generate("s", "q") == "ok"
    assert len(requests) == 3


async def test_client_error_is_not_retried():
    client, requests = make_client([(403, "forbidden")], **VERTEX)
    with pytest.raises(LLMError, match="HTTP 403") as error:
        await client.generate("s", "q")
    assert len(requests) == 1
    assert "fake-key" not in str(error.value)


async def test_copilot_sdk_call(monkeypatch):
    """Arguments nommés, sans outil, session toujours fermée (API 1.x du SDK)."""
    calls = {}

    class FakeSession:
        async def send_and_wait(self, prompt, *, timeout):
            calls["prompt"] = prompt
            return SimpleNamespace(data=SimpleNamespace(content="Réponse"))

        async def disconnect(self):
            calls["disconnected"] = True

    class FakeCopilotClient:
        def __init__(self, *, connection, use_logged_in_user):
            calls["connection"] = connection

        async def start(self):
            calls["started"] = True

        async def create_session(self, *, available_tools, system_message, model=None):
            calls.update(tools=available_tools, system=system_message, model=model)
            return FakeSession()

    connection = SimpleNamespace(for_stdio=lambda *, path: "stdio")
    monkeypatch.setitem(
        sys.modules,
        "copilot",
        SimpleNamespace(CopilotClient=FakeCopilotClient, RuntimeConnection=connection),
    )
    client = LLMClient(Settings(_env_file=None, llm_model="un-modele"))
    assert await client.generate("système", "question") == "Réponse"
    assert calls["tools"] == []
    assert calls["system"] == {"mode": "replace", "content": "système"}
    assert calls["model"] == "un-modele"
    assert calls["prompt"] == "Utilisateur: question"
    assert calls["disconnected"] is True


# ── Routage ──


async def route(answer):
    orchestrator = Orchestrator()
    orchestrator.llm, requests = make_client([(200, answer)], **VERTEX)
    decision = await orchestrator.route("Fais-moi une fiche sur MongoDB")
    assert json.loads(requests[0].content)["temperature"] == 0.0
    return decision


async def test_route_reads_fenced_json():
    decision = await route(
        '```json\n{"primary_agent": "notes", "supporting_agents": ["rag", "notes", "inconnu"],'
        ' "needs_rag_context": true, "course_filter": "SGD", "doc_type_filter": "null"}\n```'
    )
    assert decision["primary_agent"] == "notes"
    assert decision["supporting_agents"] == ["rag"]
    assert decision["course_filter"] == "SGD"
    assert decision["doc_type_filter"] is None


@pytest.mark.parametrize(
    "answer",
    ["Je pense à l'agent notes.", "[]", '{"primary_agent": "cuisine"}', '{"reasoning": "?"}'],
)
async def test_route_falls_back_to_rag(answer):
    decision = await route(answer)
    assert decision["primary_agent"] == "rag"
    assert decision["needs_rag_context"] is True
