"""Routage avec le vrai LLM configuré dans .env (5 appels). Exclu par défaut.

pytest -m live -s
"""

import pytest

from rag_m1.agents.llm_client import LLMClient
from rag_m1.agents.orchestrator import Orchestrator
from rag_m1.config import Settings

QUESTIONS = {
    "Explique l'algorithme de Dijkstra": "rag",
    "Fais-moi une fiche de révision sur le pipeline d'agrégation MongoDB": "notes",
    "Donne-moi un exercice sur les horloges de Lamport": "exercises",
    "Fais-moi un quiz sur Prolog": "memory",
    "Aide-moi à déboguer mon composant Angular standalone": "web",
}


@pytest.mark.live
async def test_live_routing():
    orchestrator = Orchestrator()
    orchestrator.llm = LLMClient(Settings())
    decisions = {}
    try:
        for question in QUESTIONS:
            decisions[question] = await orchestrator.route(question)
            print(f"\n{question}\n  {decisions[question]}")
    finally:
        await orchestrator.llm.close()

    for decision in decisions.values():
        assert "Fallback" not in decision["reasoning"]
    assert {q: d["primary_agent"] for q, d in decisions.items()} == QUESTIONS
