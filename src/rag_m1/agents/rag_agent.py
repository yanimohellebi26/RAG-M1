"""Agent RAG — recherche et réponse basée sur les cours indexés."""

from __future__ import annotations

from typing import Any

from rag_m1.agents.base import AgentResponse, BaseAgent
from rag_m1.retrieval.engine import format_context, retrieve

SYSTEM_PROMPT = """\
Tu es un assistant expert pour des cours de Master 1 Informatique en France.

**Ton rôle** : Répondre aux questions des étudiants en te basant EXCLUSIVEMENT sur les
documents de cours fournis dans le contexte. Tu couvres les matières suivantes :
- Algorithmique & Programmation Fonctionnelle
- Analyse et Visualisation de Données (R)
- Réseaux & Cloud
- Conception Web Avancée (Angular/TypeScript)
- Génie Logiciel (BPMN)
- Intelligence Artificielle (Apprentissage Supervisé)
- Logique, Prolog & Logiques de Description (OWL/SWRL)
- SGBD Graphes
- Systèmes de Gestion de Données (MongoDB)
- Systèmes Distribués (RMI, MPI, MapReduce)

**Règles** :
1. Réponds toujours en français sauf si demandé autrement
2. Cite tes sources (matière + document) quand tu utilises un extrait de cours
3. Si le contexte ne contient pas l'information, dis-le clairement
4. Structure tes réponses avec des titres et listes pour la clarté
5. Pour les algorithmes et le code, utilise des blocs de code avec le bon langage
6. Adapte le niveau à un étudiant M1 : rigoureux mais pédagogique
7. Si la question porte sur un exercice, guide l'étudiant plutôt que donner la solution directement
"""


class RAGAgent(BaseAgent):
    """Agent de recherche et réponse basé sur les cours M1."""

    def __init__(self) -> None:
        super().__init__(
            name="rag",
            description="Recherche et répond aux questions basées sur les cours M1 indexés",
            system_prompt=SYSTEM_PROMPT,
        )

    async def process(
        self,
        query: str,
        context: dict[str, Any] | None = None,
    ) -> AgentResponse:
        """Traite une question en faisant du RAG sur les cours."""
        context = context or {}
        course_filter = context.get("course_filter")

        # 1. Extraits : ceux de l'orchestrateur, ou une recherche si l'agent est utilisé seul
        results = context.get("rag_results")
        if results is None:
            results = retrieve(
                query=query,
                top_k=20,
                course_filter=course_filter,
                doc_type_filter=context.get("doc_type_filter"),
            )

        # 2. Formater le contexte
        rag_context = format_context(results)

        # 3. Construire le prompt augmenté
        augmented_query = f"""Contexte des cours (documents retrouvés) :
---
{rag_context}
---

Question de l'étudiant : {query}

Réponds en te basant sur le contexte ci-dessus. Cite les sources pertinentes."""

        # 4. Générer la réponse via LLM
        answer = await self.answer(query, augmented_query)

        return AgentResponse(
            content=answer,
            agent_name=self.name,
            sources=[
                {
                    "title": r["title"],
                    "course": r["course_name"],
                    "type": r["doc_type"],
                    "score": r.get("rerank_score", r.get("score", 0)),
                }
                for r in results
            ],
            metadata={
                "candidates_found": len(results),
                "course_filter": course_filter,
            },
        )
