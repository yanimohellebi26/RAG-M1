"""Client LLM unifié — interface avec GitHub Copilot SDK (Python)."""

from __future__ import annotations

import asyncio
from typing import Any

import structlog
from copilot import CopilotClient

from rag_m1.config import get_settings

logger = structlog.get_logger(__name__)


class LLMClient:
    """Client pour GitHub Copilot SDK (via Copilot CLI)."""

    def __init__(self) -> None:
        self.settings = get_settings()
        self._client: CopilotClient | None = None
        self._started = False

    async def _get_client(self) -> CopilotClient:
        if self._client is None:
            settings = self.settings
            client_kwargs: dict[str, Any] = {
                "cli_path": settings.copilot_cli_path or "copilot",
                "auto_start": True,
                "auto_restart": True,
                "log_level": "info",
            }

            if settings.copilot_cli_url:
                client_kwargs["cli_url"] = settings.copilot_cli_url

            if settings.copilot_github_token:
                client_kwargs["github_token"] = settings.copilot_github_token
                client_kwargs["use_logged_in_user"] = False
            else:
                client_kwargs["use_logged_in_user"] = settings.copilot_use_logged_in_user

            self._client = CopilotClient(client_kwargs)

        if not self._started:
            await self._client.start()
            self._started = True

        return self._client

    async def chat(
        self,
        messages: list[dict[str, str]],
        temperature: float | None = None,
        max_tokens: int | None = None,
        tools: list[dict] | None = None,
        tool_choice: str | None = None,
    ) -> dict[str, Any]:
        """Appel au modèle de chat via Copilot CLI SDK.

        Retourne un format compatible OpenAI-like pour minimiser les changements.
        """
        if tools or tool_choice:
            logger.warning("tools_not_supported_in_llm_client")

        client = await self._get_client()

        system_message, prompt = self._build_prompt(messages)

        session_config: dict[str, Any] = {
            "model": self.settings.llm_model,
        }
        if system_message:
            session_config["system_message"] = {"content": system_message}

        session = await client.create_session(session_config)

        try:
            content = await self._send_and_wait(session, prompt)
        finally:
            await session.destroy()

        return {"choices": [{"message": {"content": content}}]}

    async def generate(
        self,
        system_prompt: str,
        user_message: str,
        temperature: float | None = None,
    ) -> str:
        """Génère une réponse simple (system + user → assistant)."""
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message},
        ]
        result = await self.chat(messages, temperature=temperature)
        return result["choices"][0]["message"]["content"]

    async def _send_and_wait(self, session: Any, prompt: str) -> str:
        """Envoie un prompt et attend la réponse finale."""
        done = asyncio.Event()
        content_holder = {"content": ""}

        def on_event(event: Any) -> None:
            if event.type.value == "assistant.message":
                content_holder["content"] = event.data.content
            elif event.type.value == "session.idle":
                done.set()

        session.on(on_event)
        await session.send({"prompt": prompt})
        await done.wait()
        return content_holder["content"]

    def _build_prompt(self, messages: list[dict[str, str]]) -> tuple[str, str]:
        """Construit un prompt concaténé et un system message séparé."""
        system_message = ""
        prompt_parts: list[str] = []

        for idx, msg in enumerate(messages):
            role = msg.get("role", "user")
            content = msg.get("content", "")
            if idx == 0 and role == "system":
                system_message = content
                continue
            label = "Utilisateur" if role == "user" else "Assistant"
            prompt_parts.append(f"{label}: {content}")

        prompt = "\n".join(prompt_parts) if prompt_parts else ""
        return system_message, prompt

    async def close(self) -> None:
        """Arrête le client Copilot CLI."""
        if self._client and self._started:
            await self._client.stop()
            self._started = False


# Singleton
_llm_client: LLMClient | None = None


def get_llm_client() -> LLMClient:
    """Retourne le client LLM (singleton)."""
    global _llm_client  # noqa: PLW0603
    if _llm_client is None:
        _llm_client = LLMClient()
    return _llm_client
