"""Gestionnaire de connexions MCP (Model Context Protocol)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import structlog

from rag_m1.config import PROJECT_ROOT, get_settings

logger = structlog.get_logger(__name__)


class MCPManager:
    """Gère les connexions aux serveurs MCP."""

    def __init__(self, config_path: Path | None = None) -> None:
        self.config_path = config_path or PROJECT_ROOT / "mcp_servers.json"
        self.servers: dict[str, dict[str, Any]] = {}
        self._load_config()

    def _load_config(self) -> None:
        """Charge la configuration des serveurs MCP."""
        if not self.config_path.exists():
            logger.warning("mcp_config_not_found", path=str(self.config_path))
            return

        with open(self.config_path, encoding="utf-8") as f:
            config = json.load(f)

        self.servers = config.get("mcpServers", {})
        self._resolve_env_vars()
        logger.info("mcp_config_loaded", servers=list(self.servers.keys()))

    def _resolve_env_vars(self) -> None:
        """Résout les variables d'environnement dans la config."""
        import os

        settings = get_settings()

        env_mapping = {
            "${MCP_BRAVE_API_KEY}": settings.mcp_brave_api_key,
            "${MCP_NOTION_TOKEN}": settings.mcp_notion_token,
            "${MCP_ANKI_CONNECT_URL}": settings.mcp_anki_connect_url,
        }

        for server_config in self.servers.values():
            env = server_config.get("env", {})
            for key, value in env.items():
                if isinstance(value, str) and value in env_mapping:
                    env[key] = env_mapping[value]

    def get_server_config(self, name: str) -> dict[str, Any] | None:
        """Retourne la config d'un serveur MCP."""
        return self.servers.get(name)

    def list_servers(self) -> list[dict[str, str]]:
        """Liste tous les serveurs MCP configurés."""
        return [
            {
                "name": name,
                "description": config.get("description", ""),
                "command": config.get("command", ""),
            }
            for name, config in self.servers.items()
        ]

    def get_tools_for_agent(self, agent_name: str) -> list[str]:
        """Retourne les serveurs MCP recommandés pour un agent."""
        agent_mcp_mapping = {
            "rag": ["filesystem", "arxiv"],
            "notes": ["notion", "filesystem"],
            "exercises": ["filesystem"],
            "memory": ["anki"],
            "web": ["filesystem"],
            "research": ["arxiv", "brave-search", "context7"],
        }
        return agent_mcp_mapping.get(agent_name, [])
