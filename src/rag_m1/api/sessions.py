"""Conversations de l'API : un orchestrateur, donc un historique, par session."""

from __future__ import annotations

import asyncio
from collections import OrderedDict
from dataclasses import dataclass, field

from rag_m1.agents.orchestrator import Orchestrator


@dataclass
class Session:
    """Conversation d'un client. Le verrou traite ses questions l'une après l'autre."""

    orchestrator: Orchestrator = field(default_factory=Orchestrator)
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)


class SessionStore:
    """Sessions en mémoire ; au-delà de `max_sessions`, la plus ancienne inactive est oubliée."""

    def __init__(self, max_sessions: int = 200) -> None:
        self.max_sessions = max_sessions
        self._sessions: OrderedDict[str, Session] = OrderedDict()

    def get(self, session_id: str) -> Session:
        """Retourne la session, créée au premier appel."""
        session = self._sessions.get(session_id)
        if session is None:
            session = self._sessions[session_id] = Session()
        self._sessions.move_to_end(session_id)
        while len(self._sessions) > self.max_sessions:
            self._sessions.popitem(last=False)
        return session

    def __len__(self) -> int:
        return len(self._sessions)
