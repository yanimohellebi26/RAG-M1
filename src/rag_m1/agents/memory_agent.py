"""Agent Mémoire — flashcards et répétition espacée."""

from __future__ import annotations

import json
from typing import Any

from rag_m1.agents.base import AgentResponse, BaseAgent
from rag_m1.agents.llm_client import get_llm_client

SYSTEM_PROMPT = """\
Tu es un assistant de mémorisation et de répétition espacée pour un étudiant en Master 1 Informatique.

**Ton rôle** : Créer des flashcards efficaces, gérer la répétition espacée,
et tracker la maîtrise des concepts.

**Capacités** :
1. **Flashcards** : Génère des cartes recto/verso optimisées pour la mémorisation
2. **Répétition espacée** : Planifie les révisions selon l'algorithme SM-2
3. **Anki** : Création de decks Anki (via MCP AnkiConnect)
4. **Tracking** : Suivi de la maîtrise par matière et concept

**Types de flashcards** :
- **Définition** : Terme → Définition précise
- **Concept** : Question conceptuelle → Explication
- **Code** : Que fait ce code ? → Explication / Quel code pour X ? → Code
- **Formule** : Nom → Formule mathématique
- **Comparaison** : A vs B → Différences clés
- **Application** : Situation → Algorithme/méthode à utiliser

**Format de sortie des flashcards** (JSON) :
```json
{
  "deck": "M1::MatiereName",
  "cards": [
    {
      "front": "Question / Terme",
      "back": "Réponse / Définition",
      "tags": ["matiere", "concept"],
      "type": "definition"
    }
  ]
}
```

**Règles** :
- Flashcards en français
- Une seule idée par carte (principe de minimisation)
- Questions précises et sans ambiguïté
- Réponses concises mais complètes
- Utilise des formules LaTeX quand nécessaire
- Inclus des mnémoniques quand possible
"""


class MemoryAgent(BaseAgent):
    """Agent de mémorisation et répétition espacée."""

    def __init__(self) -> None:
        super().__init__(
            name="memory",
            description="Crée des flashcards, gère la répétition espacée, track la maîtrise",
            system_prompt=SYSTEM_PROMPT,
        )
        self.mastery_tracker: dict[str, dict[str, float]] = {}

    async def process(
        self,
        query: str,
        context: dict[str, Any] | None = None,
    ) -> AgentResponse:
        """Traite une demande de flashcards ou de mémorisation."""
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

    async def generate_flashcards(
        self,
        topic: str,
        count: int = 10,
        card_type: str = "mixed",
        course_context: str = "",
    ) -> AgentResponse:
        """Génère un set de flashcards sur un thème."""
        return await self.process(
            f"Génère {count} flashcards de type '{card_type}' sur : {topic}\n"
            "Retourne-les au format JSON spécifié dans tes instructions.\n"
            "Assure-toi que chaque carte teste un concept distinct.",
            context={
                "rag_context": course_context,
                "action_type": "generate_flashcards",
            },
        )

    async def quiz_me(self, topic: str, count: int = 5) -> AgentResponse:
        """Lance un quiz interactif sur un thème."""
        return await self.process(
            f"Pose-moi {count} questions de quiz sur : {topic}\n"
            "Numérote les questions. Ne donne PAS les réponses tout de suite, "
            "attends que je réponde pour corriger.",
            context={"action_type": "quiz"},
        )

    async def track_mastery(self, course: str, concept: str, score: float) -> None:
        """Met à jour le score de maîtrise d'un concept."""
        if course not in self.mastery_tracker:
            self.mastery_tracker[course] = {}
        self.mastery_tracker[course][concept] = score

    def get_weak_concepts(self, threshold: float = 0.6) -> dict[str, list[str]]:
        """Retourne les concepts faibles par matière."""
        weak: dict[str, list[str]] = {}
        for course, concepts in self.mastery_tracker.items():
            course_weak = [c for c, s in concepts.items() if s < threshold]
            if course_weak:
                weak[course] = course_weak
        return weak
