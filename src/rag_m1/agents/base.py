"""Agent de base — classe abstraite pour tous les agents."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import structlog

from rag_m1.agents.llm_client import get_llm_client

logger = structlog.get_logger(__name__)


@dataclass
class Message:
    """Message dans la conversation."""

    role: str  # "user", "assistant", "system", "tool"
    content: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class AgentResponse:
    """Réponse d'un agent."""

    content: str
    agent_name: str
    sources: list[dict] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    tool_calls: list[dict] = field(default_factory=list)


class BaseAgent(ABC):
    """Classe de base pour tous les agents spécialisés."""

    def __init__(self, name: str, description: str, system_prompt: str) -> None:
        self.name = name
        self.description = description
        self.system_prompt = system_prompt
        self.conversation_history: list[Message] = []
        self.logger = structlog.get_logger(f"agent.{name}")

    @abstractmethod
    async def process(self, query: str, context: dict[str, Any] | None = None) -> AgentResponse:
        """Traite une requête et retourne une réponse."""
        ...

    async def answer(self, query: str, prompt: str) -> str:
        """Interroge le LLM avec `prompt`, à la suite de la conversation.

        L'historique retient la question, pas le prompt : les extraits de cours
        joints à une question n'ont pas à être renvoyés avec les suivantes. Rien
        n'est retenu si l'appel échoue.
        """
        messages = self.get_history_for_llm()
        messages.append({"role": "user", "content": prompt})
        response = await get_llm_client().chat(messages)
        known = "\n".join(m["content"] for m in messages if m["role"] == "user")
        content = self.review(response["choices"][0]["message"]["content"], known)

        self.add_message("user", query)
        self.add_message("assistant", content)
        return content

    def review(self, content: str, known: str) -> str:
        """Contrôle la réponse du LLM avant de la rendre ; `known` : questions et extraits reçus."""
        return content

    def add_message(self, role: str, content: str, **metadata: Any) -> None:
        """Ajoute un message à l'historique."""
        self.conversation_history.append(
            Message(role=role, content=content, metadata=metadata)
        )

    def get_history_for_llm(self, max_messages: int = 20) -> list[dict[str, str]]:
        """Retourne l'historique formaté pour l'API LLM."""
        messages = [{"role": "system", "content": self.system_prompt}]
        recent = self.conversation_history[-max_messages:]
        for msg in recent:
            messages.append({"role": msg.role, "content": msg.content})
        return messages

    def clear_history(self) -> None:
        """Réinitialise l'historique conversationnel."""
        self.conversation_history.clear()

    def __repr__(self) -> str:
        return f"<{self.__class__.__name__} name={self.name!r}>"
