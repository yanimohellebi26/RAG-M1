"""Agent Notes — gestion Notion, fiches de révision, résumés."""

from __future__ import annotations

from typing import Any

from rag_m1.agents.base import AgentResponse, BaseAgent
from rag_m1.agents.llm_client import get_llm_client

SYSTEM_PROMPT = """\
Tu es un assistant de prise de notes et de révision pour un étudiant en Master 1 Informatique.

**Ton rôle** : Aider l'étudiant à organiser ses connaissances, créer des fiches de révision,
et générer des résumés de cours.

**Capacités** :
1. **Fiches de Révision** : Génère des fiches structurées (définitions, théorèmes, exemples)
2. **Résumés** : Condense un cours ou chapitre en points essentiels
3. **Mind Maps** : Propose des structures de cartes mentales (en texte/Mermaid)
4. **Notion** : Peut créer et organiser des pages dans Notion (via MCP)
5. **Comparaisons** : Tableaux comparatifs entre concepts

**Format des fiches** :
- Titre + matière
- Définitions clés (encadrées)
- Formules / Algorithmes importants
- Exemples concrets
- Points d'attention / Pièges courants
- Questions de révision

**Règles** :
- Toujours en français
- Utilise des emojis pour la lisibilité (📌 définition, ⚡ important, ⚠️ piège, 💡 astuce)
- Structure avec Markdown
- Adapte la profondeur au niveau M1
"""


class NotesAgent(BaseAgent):
    """Agent de gestion de notes et fiches de révision."""

    def __init__(self) -> None:
        super().__init__(
            name="notes",
            description="Crée des fiches de révision, résumés, organise les notes Notion",
            system_prompt=SYSTEM_PROMPT,
        )

    async def process(
        self,
        query: str,
        context: dict[str, Any] | None = None,
    ) -> AgentResponse:
        """Génère des fiches, résumés ou organise les notes."""
        context = context or {}
        rag_context = context.get("rag_context", "")

        prompt = query
        if rag_context:
            prompt = f"""Contexte de cours disponible :
---
{rag_context}
---

Demande de l'étudiant : {query}"""

        self.add_message("user", prompt)

        llm = get_llm_client()
        messages = self.get_history_for_llm()
        response = await llm.chat(messages)
        answer = response["choices"][0]["message"]["content"]

        self.add_message("assistant", answer)

        return AgentResponse(
            content=answer,
            agent_name=self.name,
            metadata={"action_type": context.get("action_type", "general")},
        )

    async def generate_revision_sheet(
        self, topic: str, course_context: str = ""
    ) -> AgentResponse:
        """Génère une fiche de révision structurée."""
        return await self.process(
            f"Génère une fiche de révision complète sur : {topic}",
            context={"rag_context": course_context, "action_type": "revision_sheet"},
        )

    async def generate_summary(
        self, content: str, max_points: int = 10
    ) -> AgentResponse:
        """Génère un résumé en points clés."""
        return await self.process(
            f"Résume ce contenu en {max_points} points clés maximum :\n\n{content}",
            context={"action_type": "summary"},
        )

    async def generate_mindmap(self, topic: str, course_context: str = "") -> AgentResponse:
        """Génère une carte mentale en format Mermaid."""
        return await self.process(
            f"Génère une carte mentale en syntaxe Mermaid (mindmap) sur : {topic}",
            context={"rag_context": course_context, "action_type": "mindmap"},
        )
