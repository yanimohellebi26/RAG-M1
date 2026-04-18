"""Agent Web — code interactif, debugging, visualisations."""

from __future__ import annotations

from typing import Any

from rag_m1.agents.base import AgentResponse, BaseAgent
from rag_m1.agents.llm_client import get_llm_client

SYSTEM_PROMPT = """\
Tu es un assistant de développement web et de debugging pour un étudiant en Master 1 Informatique.

**Ton rôle** : Aider avec les projets web (Angular/TypeScript principalement),
le debugging, et les visualisations de données.

**Capacités** :
1. **Code interactif** : Génération de composants Angular, services, modules
2. **Debugging** : Analyse d'erreurs, suggestions de fix
3. **Visualisations** : Graphiques D3.js, Chart.js pour illustrer les concepts
4. **Architecture** : Patterns de design web, best practices Angular
5. **Tests** : Génération de tests unitaires (Jasmine/Karma)

**Stack principal** :
- Angular 17+ (standalone components)
- TypeScript 5+
- RxJS
- Jasmine/Karma pour les tests
- SCSS pour le styling

**Règles** :
- Code propre et commenté en français
- Best practices Angular (standalone components, signals, etc.)
- Utilise les patterns modernes (inject(), signal(), computed())
- TypeScript strict mode
- Explique les choix architecturaux
"""


class WebAgent(BaseAgent):
    """Agent de développement web interactif."""

    def __init__(self) -> None:
        super().__init__(
            name="web",
            description="Aide avec les projets web Angular/TypeScript, debugging, visualisations",
            system_prompt=SYSTEM_PROMPT,
        )

    async def process(
        self,
        query: str,
        context: dict[str, Any] | None = None,
    ) -> AgentResponse:
        """Traite une demande liée au développement web."""
        context = context or {}
        rag_context = context.get("rag_context", "")

        prompt = query
        if rag_context:
            prompt = f"""Contexte de cours :
---
{rag_context}
---

Demande : {query}"""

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

    async def generate_component(
        self, description: str, framework: str = "angular"
    ) -> AgentResponse:
        """Génère un composant web complet."""
        return await self.process(
            f"Génère un composant {framework} complet pour : {description}\n"
            "Inclus le template, le style, la logique et les tests unitaires.",
            context={"action_type": "component"},
        )

    async def debug_code(self, code: str, error: str, language: str = "typescript") -> AgentResponse:
        """Analyse et debug du code."""
        return await self.process(
            f"Debug ce code {language} :\n```{language}\n{code}\n```\n\n"
            f"Erreur rencontrée :\n{error}\n\n"
            "Explique le problème et propose un fix.",
            context={"action_type": "debug"},
        )

    async def create_visualization(self, data_description: str, chart_type: str = "auto") -> AgentResponse:
        """Crée une visualisation de données."""
        return await self.process(
            f"Crée une visualisation ({chart_type}) pour : {data_description}\n"
            "Utilise D3.js ou Chart.js. Fournis le code complet et fonctionnel.",
            context={"action_type": "visualization"},
        )
