"""Agent Recherche — questions de recherche et de documentation, sans accès en ligne."""

from __future__ import annotations

from typing import Any

from rag_m1.agents.base import AgentResponse, BaseAgent
from rag_m1.agents.references import remove_unverified_references

SYSTEM_PROMPT = """\
Tu es un assistant de recherche académique pour un étudiant en Master 1 Informatique.

**Ton rôle** : Éclairer une question de recherche ou de documentation à partir des extraits de
cours fournis et de tes connaissances générales, puis dire où et comment vérifier.

**Tu n'as aucun accès** au web, à arXiv, à Google Scholar ni à une documentation en ligne. Tu ne
peux donc ni chercher ni vérifier un article.

**Capacités** :
1. **Notions** : Explication du sujet, des approches connues et de leur vocabulaire
2. **Vulgarisation** : Explication d'un article que l'étudiant cite ou colle dans sa question
3. **Comparatif** : Analyse comparative de technologies ou d'approches
4. **Recherche guidée** : Mots-clés (français et anglais) et bases où les essayer
   (arXiv, Google Scholar, DBLP, documentation officielle)

**Règles** :
- Ne donne aucune référence (titre d'article, auteurs, revue, date de publication, DOI, numéro
  arXiv, lien) qui ne figure pas dans la question ou dans les extraits de cours
- Si l'étudiant demande des articles, une bibliographie ou un lien, dis dès le début que tu n'as
  pas d'accès aux bases d'articles, puis propose la recherche guidée à la place
- Cite les extraits de cours utilisés (matière + document)
- Distingue clairement ce qui vient du cours, de tes connaissances et de ton interprétation
- Résume avant de donner les détails
"""


class ResearchAgent(BaseAgent):
    """Agent de recherche : notions, comparatifs et pistes, sans référence non vérifiée."""

    def __init__(self) -> None:
        super().__init__(
            name="research",
            description="Questions de recherche et de documentation : notions, comparatifs, mots-clés",
            system_prompt=SYSTEM_PROMPT,
        )

    def review(self, content: str, known: str) -> str:
        return remove_unverified_references(content, known)

    async def process(
        self,
        query: str,
        context: dict[str, Any] | None = None,
    ) -> AgentResponse:
        """Répond à une question de recherche à partir du cours et des connaissances du LLM."""
        context = context or {}
        rag_context = context.get("rag_context", "")

        prompt = query
        if rag_context:
            prompt = f"""Contexte de cours pertinent :
---
{rag_context}
---

Recherche demandée : {query}"""

        answer = await self.answer(query, prompt)

        return AgentResponse(
            content=answer,
            agent_name=self.name,
            metadata={
                "action_type": context.get("action_type", "general"),
                "search_type": context.get("search_type"),
            },
        )

    async def explain_paper(self, paper_ref: str) -> AgentResponse:
        """Explique un paper de manière accessible."""
        return await self.process(
            f"Explique ce paper de manière accessible pour un étudiant M1 : {paper_ref}\n"
            "Structure : 1) Problème résolu, 2) Approche, 3) Résultats clés, "
            "4) Lien avec le programme M1, 5) Limites",
            context={"action_type": "explain_paper"},
        )

    async def technology_comparison(self, tech_a: str, tech_b: str, criteria: str = "") -> AgentResponse:
        """Compare deux technologies/approches."""
        criteria_str = f" selon les critères : {criteria}" if criteria else ""
        return await self.process(
            f"Compare {tech_a} vs {tech_b}{criteria_str}\n"
            "Fournis un tableau comparatif structuré et une recommandation contextualisée.",
            context={"action_type": "comparison"},
        )
