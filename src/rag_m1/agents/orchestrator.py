"""Orchestrateur — agent principal qui coordonne les agents spécialisés."""

from __future__ import annotations

import asyncio
import json
import re
from typing import Any

import structlog

from rag_m1.agents.base import AgentResponse, BaseAgent
from rag_m1.agents.exercises_agent import ExercisesAgent
from rag_m1.agents.llm_client import get_llm_client
from rag_m1.agents.memory_agent import MemoryAgent
from rag_m1.agents.notes_agent import NotesAgent
from rag_m1.agents.rag_agent import RAGAgent
from rag_m1.agents.references import remove_unverified_references
from rag_m1.agents.research_agent import ResearchAgent
from rag_m1.agents.web_agent import WebAgent
from rag_m1.courses import get_all_courses
from rag_m1.retrieval.engine import format_context, retrieve

logger = structlog.get_logger(__name__)

COURSE_CODES = {course.code for course in get_all_courses()}
DOC_TYPES = {"cm", "td", "tp", "exam", "correction", "project", "other"}

# Façons de demander un type de document ; « other » ne se demande pas. Parler d'un examen à venir,
# de son projet ou de la correction de son code n'en est pas une : le cours resterait caché.
_WORK = r"(?:tds?|tps?|exercices?|examens?|partiels?|contrôles?|annales?|sujets?)"
DOC_TYPE_WORDS = {
    "cm": r"cm|cours magistra(?:l|ux)|diapos?|slides?",
    "td": r"tds?|travaux dirigés",
    "tp": r"tps?|travaux pratiques",
    "exam": r"annales?|(?:sujets?|énoncés?) (?:d['’]|de |du |de l['’])(?:examens?|partiels?|contrôles?)"
    r"|(?:anciens?|derniers?|précédents?) (?:examens?|partiels?|contrôles?)"
    r"|(?:examens?|partiels?) (?:de |d['’])?20\d\d",
    "correction": rf"corrigés?|corrections? (?:du |des |de l['’]|de la ){_WORK}",
    "project": r"(?:sujets?|énoncés?|consignes?|cahiers? des charges) (?:du|de|des) projets?",
}

ROUTING_PROMPT = """\
Tu es le routeur d'un système multi-agents pour un étudiant en Master 1 Informatique.

Analyse la requête de l'utilisateur et détermine quel(s) agent(s) spécialisé(s) doivent la traiter.

**Agents disponibles** :
1. `rag` — Questions sur le contenu des cours (définitions, explications, théorèmes)
2. `notes` — Création de fiches de révision, résumés, mind maps, organisation Notion
3. `exercises` — Exercices pratiques, correction de code, suggestions LeetCode
4. `memory` — Flashcards, quiz, répétition espacée, suivi de maîtrise
5. `web` — Développement web (Angular/TypeScript), debugging, visualisations
6. `research` — Recherche académique, papers, documentation technique, veille

**Règles de routage** :
- Pour les questions factuelles sur les cours → `rag`
- "Fais-moi une fiche" / "Résume" → `notes` (+ `rag` pour le contexte)
- "Exercice" / "Entraîne-moi" / "Corrige" → `exercises` (+ `rag` pour le contexte)
- "Flashcard" / "Quiz" / "Révise" → `memory` (+ `rag` pour le contexte)
- Questions Angular/TypeScript/web → `web` (+ `rag` pour le contexte)
- "Cherche un paper" / "Documentation" → `research`
- Questions complexes → peut combiner plusieurs agents

Réponds UNIQUEMENT avec un JSON valide :
```json
{
    "primary_agent": "agent_name",
    "supporting_agents": ["agent_name"],
    "needs_rag_context": true/false,
    "course_filter": "CODE_MATIERE" ou null,
    "doc_type_filter": "type" ou null,
    "reasoning": "Brève explication du routage"
}
```

Codes matières (`course_filter`) — null si la requête ne relève pas clairement d'une seule matière :
{courses}

Types de documents (`doc_type_filter`) : cm, td, tp, exam, correction, project, other — null sauf \
si l'utilisateur demande explicitement ce type de document.
""".replace(
    "{courses}",
    "\n".join(f"- {c.code} : {c.description}" for c in get_all_courses()),
)

ORCHESTRATOR_PROMPT = """\
Tu es l'assistant principal d'un étudiant en Master 1 Informatique en France.

Tu coordonnes une équipe d'agents spécialisés pour répondre aux questions de l'étudiant.
Tu reçois les réponses des agents et tu les synthétises en une réponse cohérente et complète.

**Règles** :
- Réponds toujours en français (sauf si demandé autrement)
- Synthétise les réponses des agents si plusieurs ont contribué
- Ajoute du contexte et des transitions si nécessaire
- Cite les extraits de cours utilisés par les agents ; n'ajoute aucun article, auteur ni lien
- Reste pédagogique et encourageant
- Si un agent n'a pas pu répondre, mentionne-le et propose des alternatives
"""


class InvalidRequestError(ValueError):
    """L'utilisateur a demandé un agent, une matière ou un type de document inconnu."""


class Orchestrator(BaseAgent):
    """Agent orchestrateur qui coordonne les agents spécialisés."""

    def __init__(self) -> None:
        super().__init__(
            name="orchestrator",
            description="Coordonne les agents spécialisés et synthétise les réponses",
            system_prompt=ORCHESTRATOR_PROMPT,
        )
        # Initialise tous les agents
        self.agents: dict[str, BaseAgent] = {
            "rag": RAGAgent(),
            "notes": NotesAgent(),
            "exercises": ExercisesAgent(),
            "memory": MemoryAgent(),
            "web": WebAgent(),
            "research": ResearchAgent(),
        }
        self.llm = get_llm_client()

    async def route(self, query: str) -> dict[str, Any]:
        """Détermine le routage de la requête vers les agents appropriés."""
        messages = [
            {"role": "system", "content": ROUTING_PROMPT},
            {"role": "user", "content": query},
        ]

        try:
            response = await self.llm.chat(messages, temperature=0.0)
            content = response["choices"][0]["message"]["content"]

            # Extraire le JSON de la réponse
            # Cherche le JSON dans la réponse (peut être entouré de markdown)
            json_str = content
            if "```json" in content:
                json_str = content.split("```json")[1].split("```")[0]
            elif "```" in content:
                json_str = content.split("```")[1].split("```")[0]

            routing = self._normalize_routing(json.loads(json_str.strip()))
            logger.info(
                "routing_decision",
                primary=routing["primary_agent"],
                supporting=routing["supporting_agents"],
                reasoning=routing["reasoning"],
            )
            return routing

        except (json.JSONDecodeError, KeyError, IndexError, TypeError) as e:
            logger.warning("routing_fallback", error=str(e))
            # Fallback : utilise l'agent RAG par défaut
            return {
                "primary_agent": "rag",
                "supporting_agents": [],
                "needs_rag_context": True,
                "course_filter": None,
                "doc_type_filter": None,
                "reasoning": "Fallback vers RAG (erreur de routage)",
            }

    def _normalize_routing(self, raw: Any) -> dict[str, Any]:
        """Ne garde de la réponse du LLM que des valeurs connues du système.

        Un filtre inventé (« MATHS », la chaîne « null ») viderait la recherche.
        """
        if not isinstance(raw, dict):
            raise TypeError("la décision de routage n'est pas un objet JSON")
        primary = raw.get("primary_agent")
        if primary not in self.agents:
            raise KeyError(f"agent inconnu : {primary}")

        supporting = raw.get("supporting_agents")
        course = raw.get("course_filter")
        doc_type = raw.get("doc_type_filter")
        return {
            "primary_agent": primary,
            "supporting_agents": [
                name
                for name in (supporting if isinstance(supporting, list) else [])
                if name in self.agents and name != primary
            ],
            "needs_rag_context": raw.get("needs_rag_context") is True,
            "course_filter": course if course in COURSE_CODES else None,
            "doc_type_filter": doc_type if doc_type in DOC_TYPES else None,
            "reasoning": str(raw.get("reasoning") or ""),
        }

    @staticmethod
    def _requested_doc_type(query: str, guessed: str | None) -> str | None:
        """Garde le type deviné par le routeur si la question demande vraiment ces documents.

        Le routeur propose souvent « cm » pour une simple question de cours, ou « exam » pour
        « un exercice niveau examen », ce qui cacherait tous les documents classés autrement.
        """
        words = DOC_TYPE_WORDS.get(guessed or "")
        return guessed if words and re.search(rf"\b(?:{words})\b", query, re.IGNORECASE) else None

    @staticmethod
    def _check(value: str | None, allowed: set[str], label: str) -> str | None:
        """Retrouve la valeur connue, sans tenir compte de la casse (« sgd » → « SGD »)."""
        if not value:
            return None
        for known in allowed:
            if known.lower() == value.strip().lower():
                return known
        raise InvalidRequestError(
            f"{label} inconnu(e) : {value}. Valeurs possibles : {', '.join(sorted(allowed))}"
        )

    @staticmethod
    async def _retrieve(query: str, course: str | None, doc_type: str | None) -> list[dict]:
        """Recherche dans un thread : l'embedding et le re-ranking bloqueraient l'API."""
        return await asyncio.to_thread(
            retrieve, query=query, top_k=20, course_filter=course, doc_type_filter=doc_type
        )

    async def process(
        self,
        query: str,
        context: dict[str, Any] | None = None,
        agent: str | None = None,
    ) -> AgentResponse:
        """Traite une requête utilisateur en orchestrant les agents.

        Args:
            query: Question de l'utilisateur.
            context: Filtres choisis par l'utilisateur (`course_filter`, `doc_type_filter`).
            agent: Agent imposé par l'utilisateur ; le routage par LLM est alors sauté.

        Raises:
            InvalidRequestError: agent, matière ou type de document inconnu.
        """
        context = context or {}
        user_course = self._check(context.get("course_filter"), COURSE_CODES, "matière")
        user_doc_type = self._check(context.get("doc_type_filter"), DOC_TYPES, "type de document")
        agent = self._check(agent, set(self.agents), "agent")

        # 1. Routage
        if agent:
            routing = {
                "primary_agent": agent,
                "supporting_agents": [],
                "needs_rag_context": True,
                "course_filter": None,
                "doc_type_filter": None,
                "reasoning": "Agent choisi par l'utilisateur",
            }
        else:
            routing = await self.route(query)
        primary = routing["primary_agent"]
        supporting = routing["supporting_agents"]

        # Ce que l'utilisateur demande prime sur ce que le routeur devine
        course_filter = user_course or routing["course_filter"]
        doc_type_filter = user_doc_type or self._requested_doc_type(
            query, routing["doc_type_filter"]
        )

        # 2. Récupérer le contexte RAG si nécessaire, une seule fois pour tous les agents
        rag_context = ""
        rag_sources: list[dict] = []
        if routing["needs_rag_context"] or primary == "rag" or user_course or user_doc_type:
            rag_sources = await self._retrieve(query, course_filter, doc_type_filter)
            guessed = (course_filter, doc_type_filter) != (user_course, user_doc_type)
            if not rag_sources and guessed:
                logger.info("retry_without_guessed_filters", query=query[:80])
                course_filter, doc_type_filter = user_course, user_doc_type
                rag_sources = await self._retrieve(query, course_filter, doc_type_filter)
            rag_context = format_context(rag_sources)

        # 3. Appeler l'agent principal
        agent_context = {
            **context,
            "rag_context": rag_context,
            "rag_results": rag_sources,
            "course_filter": course_filter,
            "doc_type_filter": doc_type_filter,
        }
        primary_response = await self.agents[primary].process(query, agent_context)

        # 4. Appeler les agents de support si nécessaires
        supporting_responses: list[AgentResponse] = []
        for agent_name in supporting:
            try:
                support_resp = await self.agents[agent_name].process(query, agent_context)
                supporting_responses.append(support_resp)
            except Exception as e:
                logger.warning("supporting_agent_failed", agent=agent_name, error=str(e))

        # 5. Synthétiser si plusieurs agents ont répondu
        if supporting_responses:
            final_response = await self._synthesize(
                query, primary_response, supporting_responses
            )
            if "research" in (primary, *(r.agent_name for r in supporting_responses)):
                final_response.content = remove_unverified_references(
                    final_response.content, f"{query}\n{rag_context}"
                )
        else:
            final_response = primary_response

        # Ajouter les sources RAG
        if rag_sources and not final_response.sources:
            final_response.sources = [
                {
                    "title": r.get("title", ""),
                    "course": r.get("course_name", ""),
                    "type": r.get("doc_type", ""),
                    "score": r.get("rerank_score", r.get("score", 0)),
                }
                for r in rag_sources[:5]
            ]

        # Metadata enrichie
        final_response.metadata.update({
            "routing": routing,
            "filters": {"course": course_filter, "doc_type": doc_type_filter},
            "primary_agent": primary,
            "supporting_agents": [r.agent_name for r in supporting_responses],
        })

        # Historique de l'orchestrateur
        self.add_message("user", query)
        self.add_message("assistant", final_response.content)

        return final_response

    async def _synthesize(
        self,
        query: str,
        primary: AgentResponse,
        supporting: list[AgentResponse],
    ) -> AgentResponse:
        """Synthétise les réponses de plusieurs agents."""
        synthesis_prompt = f"""Question originale : {query}

Réponse principale (agent: {primary.agent_name}) :
{primary.content}

"""
        for resp in supporting:
            synthesis_prompt += f"""Réponse complémentaire (agent: {resp.agent_name}) :
{resp.content}

"""

        synthesis_prompt += """Synthétise ces réponses en une réponse unique, cohérente et complète.
Garde le meilleur de chaque contribution sans redondance."""

        messages = self.get_history_for_llm()
        messages.append({"role": "user", "content": synthesis_prompt})

        response = await self.llm.chat(messages)
        content = response["choices"][0]["message"]["content"]

        return AgentResponse(
            content=content,
            agent_name="orchestrator",
            sources=primary.sources,
            metadata={
                "synthesized": True,
                "agents_used": [primary.agent_name] + [r.agent_name for r in supporting],
            },
        )

    def get_agent(self, name: str) -> BaseAgent | None:
        """Retourne un agent par son nom."""
        return self.agents.get(name)

    def list_agents(self) -> list[dict[str, str]]:
        """Liste tous les agents disponibles."""
        return [
            {"name": agent.name, "description": agent.description}
            for agent in self.agents.values()
        ]
