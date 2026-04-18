"""Agent de base — classe abstraite pour tous les agents."""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import structlog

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
