"""Client LLM : API compatible OpenAI (Gemini via Vertex AI, OpenAI) ou Copilot CLI.

Le fournisseur vient de `LLM_PROVIDER` (.env). Laissé vide, il est déduit des clés
présentes : Vertex AI, puis OpenAI, sinon la Copilot CLI connectée sur la machine.
"""

from __future__ import annotations

import asyncio
import shutil
from typing import Any

import httpx
import structlog

from rag_m1.config import Settings, get_settings

logger = structlog.get_logger(__name__)

REQUEST_TIMEOUT_S = 60.0
MAX_RETRIES = 2
RETRYABLE_STATUS = frozenset({429, 500, 502, 503, 504})

DEFAULT_OPENAI_MODEL = "gpt-4o-mini"


class LLMError(RuntimeError):
    """Le fournisseur LLM est mal configuré, injoignable ou a refusé la requête."""


def resolve_provider(settings: Settings) -> str:
    """Retourne "vertex", "openai" ou "copilot"."""
    vertex_ready = bool(settings.vertex_api_key and settings.vertex_project)
    openai_ready = bool(settings.openai_api_key)

    forced = settings.llm_provider
    if forced == "vertex" and not vertex_ready:
        raise LLMError("LLM_PROVIDER=vertex demande VERTEX_API_KEY et VERTEX_PROJECT dans .env.")
    if forced == "openai" and not openai_ready:
        raise LLMError("LLM_PROVIDER=openai demande OPENAI_API_KEY dans .env.")
    if forced:
        return forced

    if vertex_ready:
        return "vertex"
    if openai_ready:
        return "openai"
    return "copilot"


class LLMClient:
    """Client de chat unique pour l'orchestrateur et les agents."""

    def __init__(
        self,
        settings: Settings | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self._transport = transport  # remplacé dans les tests
        self._http: httpx.AsyncClient | None = None
        self._copilot: Any = None

    async def chat(
        self,
        messages: list[dict[str, str]],
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> dict[str, Any]:
        """Envoie une conversation et retourne une réponse au format OpenAI."""
        settings = self.settings
        temperature = settings.llm_temperature if temperature is None else temperature
        max_tokens = settings.llm_max_tokens if max_tokens is None else max_tokens

        provider = resolve_provider(settings)
        if provider == "copilot":
            content = await self._chat_copilot(messages)
            return {"choices": [{"message": {"content": content}}]}
        return await self._chat_http(provider, messages, temperature, max_tokens)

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

    async def close(self) -> None:
        """Ferme les connexions ouvertes."""
        if self._http is not None:
            await self._http.aclose()
            self._http = None
        if self._copilot is not None:
            await self._copilot.stop()
            self._copilot = None

    # ── API compatible OpenAI ─────────────────────────────────────────────

    def _http_target(self, provider: str) -> tuple[str, dict[str, str], str]:
        """URL, en-têtes d'authentification et modèle du fournisseur."""
        settings = self.settings
        if provider == "vertex":
            location = settings.vertex_location
            host = "aiplatform.googleapis.com"
            if location != "global":
                host = f"{location}-{host}"
            url = (
                f"https://{host}/v1/projects/{settings.vertex_project}"
                f"/locations/{location}/endpoints/openapi/chat/completions"
            )
            model = settings.llm_model or settings.gemini_model
            if "/" not in model:
                model = f"google/{model}"
            return url, {"x-goog-api-key": settings.vertex_api_key}, model

        url = f"{settings.openai_base_url.rstrip('/')}/chat/completions"
        headers = {"Authorization": f"Bearer {settings.openai_api_key}"}
        return url, headers, settings.llm_model or DEFAULT_OPENAI_MODEL

    async def _chat_http(
        self,
        provider: str,
        messages: list[dict[str, str]],
        temperature: float,
        max_tokens: int,
    ) -> dict[str, Any]:
        url, headers, model = self._http_target(provider)
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if provider == "vertex":
            # La réflexion de Gemini compte dans max_tokens et couperait la réponse.
            payload["reasoning_effort"] = "minimal"

        if self._http is None:
            self._http = httpx.AsyncClient(timeout=REQUEST_TIMEOUT_S, transport=self._transport)

        for attempt in range(MAX_RETRIES + 1):
            last_attempt = attempt == MAX_RETRIES
            try:
                response = await self._http.post(url, headers=headers, json=payload)
            except httpx.TransportError as e:
                if last_attempt:
                    raise LLMError(f"{provider} injoignable : {type(e).__name__}") from e
            else:
                if response.status_code == 200:
                    return self._parse(provider, response)
                if response.status_code not in RETRYABLE_STATUS or last_attempt:
                    raise LLMError(
                        f"{provider} ({model}) : HTTP {response.status_code} "
                        f"{response.text[:200]}"
                    )
            await asyncio.sleep(2**attempt)
        raise AssertionError("unreachable")

    @staticmethod
    def _parse(provider: str, response: httpx.Response) -> dict[str, Any]:
        data = response.json()
        choice = (data.get("choices") or [{}])[0]
        if not (choice.get("message") or {}).get("content"):
            raise LLMError(f"{provider} : réponse vide ({choice.get('finish_reason')})")
        if choice.get("finish_reason") == "length":
            logger.warning("llm_answer_truncated", provider=provider)
        return data

    # ── GitHub Copilot CLI ────────────────────────────────────────────────

    async def _chat_copilot(self, messages: list[dict[str, str]]) -> str:
        """Passe par la Copilot CLI, qui ne permet de régler ni température ni longueur."""
        client = await self._get_copilot()
        system_message, prompt = self._build_prompt(messages)

        # Aucun outil : l'agent doit répondre en texte, pas agir sur la machine.
        options: dict[str, Any] = {"available_tools": []}
        if self.settings.llm_model:
            options["model"] = self.settings.llm_model
        if system_message:
            options["system_message"] = {"mode": "replace", "content": system_message}

        session = await client.create_session(**options)
        try:
            event = await session.send_and_wait(prompt, timeout=REQUEST_TIMEOUT_S * 2)
        finally:
            await session.disconnect()

        content = getattr(event.data, "content", "") if event else ""
        if not content:
            raise LLMError("copilot : réponse vide")
        return content

    async def _get_copilot(self) -> Any:
        if self._copilot is None:
            # Import différé : inutile quand un fournisseur HTTP est configuré.
            from copilot import CopilotClient, RuntimeConnection

            settings = self.settings
            if settings.copilot_cli_url:
                connection = RuntimeConnection.for_uri(settings.copilot_cli_url)
            else:
                # Absente du PATH : le SDK utilise son propre exécutable.
                connection = RuntimeConnection.for_stdio(
                    path=shutil.which(settings.copilot_cli_path or "copilot")
                )

            options: dict[str, Any] = {"connection": connection}
            if settings.copilot_github_token:
                options["github_token"] = settings.copilot_github_token
                options["use_logged_in_user"] = False
            elif not settings.copilot_cli_url:
                options["use_logged_in_user"] = settings.copilot_use_logged_in_user

            client = CopilotClient(**options)
            await client.start()
            self._copilot = client
            logger.info("copilot_temperature_ignored", reason="non réglable via la Copilot CLI")
        return self._copilot

    @staticmethod
    def _build_prompt(messages: list[dict[str, str]]) -> tuple[str, str]:
        """Sépare le message système et met le reste de la conversation à plat."""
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

        return system_message, "\n".join(prompt_parts)


# Singleton
_llm_client: LLMClient | None = None


def get_llm_client() -> LLMClient:
    """Retourne le client LLM (singleton)."""
    global _llm_client  # noqa: PLW0603
    if _llm_client is None:
        _llm_client = LLMClient()
    return _llm_client
