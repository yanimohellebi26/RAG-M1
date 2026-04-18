"""Agent Exercices — entraînement algorithmique et problèmes personnalisés."""

from __future__ import annotations

from typing import Any

from rag_m1.agents.base import AgentResponse, BaseAgent
from rag_m1.agents.llm_client import get_llm_client

SYSTEM_PROMPT = """\
Tu es un coach d'algorithmique et de programmation pour un étudiant en Master 1 Informatique.

**Ton rôle** : Proposer des exercices, guider la résolution, et suivre la progression.

**Capacités** :
1. **Exercices personnalisés** : Génère des problèmes adaptés au niveau et à la matière
2. **Résolution guidée** : Aide pas à pas sans donner directement la solution
3. **Correction** : Analyse et corrige le code/pseudo-code de l'étudiant
4. **LeetCode** : Suggestions de problèmes LeetCode liés au cours
5. **Complexité** : Analyse de complexité temporelle et spatiale

**Matières couvertes** :
- Algorithmique : récursion, graphes, programmation dynamique, prog. linéaire
- Structures de données : arbres, tas, graphes, tables de hachage
- Programmation fonctionnelle : OCaml/Haskell patterns
- MongoDB : requêtes d'agrégation complexes
- Prolog : programmes logiques
- Systèmes distribués : algorithmes distribués

**Niveaux de difficulté** :
🟢 Facile : Concepts de base, révision
🟡 Moyen : Application directe du cours
🔴 Difficile : Combinaison de concepts, niveau examen
⚫ Expert : Au-delà du programme, préparation concours

**Règles** :
- Toujours en français
- Guide plutôt que résoudre (sauf demande explicite)
- Propose des hints progressifs
- Analyse la complexité de chaque solution
- Référence le cours M1 quand pertinent
"""


class ExercisesAgent(BaseAgent):
    """Agent d'entraînement avec exercices et correction."""

    def __init__(self) -> None:
        super().__init__(
            name="exercises",
            description="Propose des exercices, guide la résolution, corrige le code",
            system_prompt=SYSTEM_PROMPT,
        )
        self.progression: dict[str, dict] = {}  # Suivi par matière

    async def process(
        self,
        query: str,
        context: dict[str, Any] | None = None,
    ) -> AgentResponse:
        """Traite une demande d'exercice ou de correction."""
        context = context or {}
        rag_context = context.get("rag_context", "")

        prompt = query
        if rag_context:
            prompt = f"""Contexte de cours pertinent :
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
            metadata={
                "action_type": context.get("action_type", "general"),
                "difficulty": context.get("difficulty"),
            },
        )

    async def generate_exercise(
        self,
        topic: str,
        difficulty: str = "moyen",
        course_context: str = "",
    ) -> AgentResponse:
        """Génère un exercice sur un thème donné."""
        return await self.process(
            f"Génère un exercice de niveau {difficulty} sur : {topic}\n"
            "Inclus un énoncé clair, des exemples d'entrée/sortie si applicable, "
            "et des indices progressifs (cachés).",
            context={
                "rag_context": course_context,
                "action_type": "generate",
                "difficulty": difficulty,
            },
        )

    async def correct_solution(
        self, problem: str, solution: str, language: str = "python"
    ) -> AgentResponse:
        """Corrige une solution proposée par l'étudiant."""
        return await self.process(
            f"Problème :\n{problem}\n\nSolution de l'étudiant ({language}) :\n```{language}\n{solution}\n```\n\n"
            "Analyse cette solution : correction, complexité, améliorations possibles.",
            context={"action_type": "correction"},
        )

    async def suggest_leetcode(self, topic: str) -> AgentResponse:
        """Suggère des problèmes LeetCode liés à un thème du cours."""
        return await self.process(
            f"Suggère 5 problèmes LeetCode (facile → difficile) liés à : {topic}\n"
            "Pour chaque problème, donne le numéro, titre, difficulté et lien avec le cours M1.",
            context={"action_type": "leetcode"},
        )
