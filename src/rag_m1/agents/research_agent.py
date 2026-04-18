"""Agent Recherche — papers académiques, veille, documentation."""

from __future__ import annotations

from typing import Any

from rag_m1.agents.base import AgentResponse, BaseAgent
from rag_m1.agents.llm_client import get_llm_client

SYSTEM_PROMPT = """\
Tu es un assistant de recherche académique et de veille technologique pour un étudiant
en Master 1 Informatique.

**Ton rôle** : Trouver et synthétiser des informations provenant de sources académiques,
de documentation technique et de la littérature scientifique.

**Capacités** :
1. **Papers academiques** : Recherche et résumé d'articles (arXiv, Google Scholar)
2. **Documentation** : Recherche dans la doc technique (MDN, Microsoft Learn, etc.)
3. **Veille** : Tendances et nouveautés en informatique
4. **Bibliographie** : Formatage des références (APA, IEEE)
5. **Comparatif** : Analyse comparative de technologies/approches
6. **Vulgarisation** : Explication de papers complexes
7. **Context7** : Recherche de documentation de librairies à jour

**Sources disponibles** (via MCP) :
- 🔬 arXiv : Papers en machine learning, algorithmique, systèmes distribués
- 📚 OpenEdu : Ressources éducatives ouvertes
- 🔍 Brave Search : Recherche web générale
- 📖 Microsoft Learn : Documentation Microsoft
- 📦 Context7 : Documentation technique des librairies

**Règles** :
- Cite toujours les sources avec liens
- Distingue clairement les faits des interprétations
- Mentionne la date des sources quand pertinent
- Utilise le format IEEE pour les citations académiques
- Résume avant de donner les détails
- Évalue la fiabilité des sources
"""


class ResearchAgent(BaseAgent):
    """Agent de recherche académique et veille technologique."""

    def __init__(self) -> None:
        super().__init__(
            name="research",
            description="Recherche académique, documentation technique, veille technologique",
            system_prompt=SYSTEM_PROMPT,
        )

    async def process(
        self,
        query: str,
        context: dict[str, Any] | None = None,
    ) -> AgentResponse:
        """Effectue une recherche et synthétise les résultats."""
        context = context or {}
        rag_context = context.get("rag_context", "")

        prompt = query
        if rag_context:
            prompt = f"""Contexte de cours pertinent :
---
{rag_context}
---

Recherche demandée : {query}"""

        self.add_message("user", prompt)

        llm = get_llm_client()
        messages = self.get_history_for_llm()
        response = await llm.chat(messages)
        answer = response["choices"][0]["message"]["content"]

        self.add_message("assistant", answer)

        return AgentResponse(
            content=answer,
            agent_name=self.name,
            metadata={
                "action_type": context.get("action_type", "general"),
                "search_type": context.get("search_type"),
            },
        )

    async def search_papers(self, topic: str, max_results: int = 5) -> AgentResponse:
        """Recherche des papers académiques sur un sujet."""
        return await self.process(
            f"Recherche les {max_results} papers les plus pertinents et récents sur : {topic}\n"
            "Pour chaque paper, fournis : titre, auteurs, année, résumé, et pertinence pour le M1.",
            context={"action_type": "papers", "search_type": "arxiv"},
        )

    async def explain_paper(self, paper_ref: str) -> AgentResponse:
        """Explique un paper de manière accessible."""
        return await self.process(
            f"Explique ce paper de manière accessible pour un étudiant M1 : {paper_ref}\n"
            "Structure : 1) Problème résolu, 2) Approche, 3) Résultats clés, "
            "4) Lien avec le programme M1, 5) Limites",
            context={"action_type": "explain_paper"},
        )

    async def search_documentation(self, technology: str, query: str) -> AgentResponse:
        """Recherche dans la documentation technique."""
        return await self.process(
            f"Recherche dans la documentation de {technology} : {query}\n"
            "Fournis des exemples de code si pertinent.",
            context={"action_type": "documentation", "search_type": "docs"},
        )

    async def technology_comparison(self, tech_a: str, tech_b: str, criteria: str = "") -> AgentResponse:
        """Compare deux technologies/approches."""
        criteria_str = f" selon les critères : {criteria}" if criteria else ""
        return await self.process(
            f"Compare {tech_a} vs {tech_b}{criteria_str}\n"
            "Fournis un tableau comparatif structuré et une recommandation contextualisée.",
            context={"action_type": "comparison"},
        )
