"""Configuration globale chargée depuis .env et défauts."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Paramètres centralisés pour tout le système RAG-M1."""

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- LLM ---
    # Vide : déduit des clés présentes (voir agents/llm_client.py)
    llm_provider: Literal["", "vertex", "openai", "copilot"] = ""
    # Vide : modèle par défaut du fournisseur
    llm_model: str = ""
    llm_temperature: float = 0.1
    llm_max_tokens: int = 4096
    # Gemini seulement : sa réflexion compte dans llm_max_tokens et couperait la réponse
    llm_reasoning_effort: str = "minimal"

    vertex_api_key: str = ""
    vertex_project: str = ""
    vertex_location: str = "global"
    gemini_model: str = "gemini-3.5-flash"

    openai_api_key: str = ""
    openai_base_url: str = "https://api.openai.com/v1"

    copilot_github_token: str = ""
    copilot_cli_path: str = "copilot"
    copilot_cli_url: str = ""
    copilot_use_logged_in_user: bool = True

    # --- Embeddings ---
    embedding_model: str = "BAAI/bge-m3"
    embedding_dimension: int = 1024

    # --- Qdrant ---
    qdrant_host: str = "localhost"
    qdrant_port: int = 6333
    qdrant_collection: str = "m1_courses"
    qdrant_api_key: str = ""

    # --- Reranking ---
    reranker_model: str = "BAAI/bge-reranker-v2-m3"
    reranker_top_n: int = 5

    # --- Document Processing ---
    courses_dir: Path = Field(default=PROJECT_ROOT / "Master1")
    chunk_size: int = 512
    chunk_overlap: int = 64

    # --- MCP ---
    mcp_notion_token: str = ""
    mcp_brave_api_key: str = ""
    mcp_anki_connect_url: str = "http://localhost:8765"

    # --- API ---
    api_host: str = "127.0.0.1"
    api_port: int = 8000

    # --- Logging ---
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"


# Singleton
_settings: Settings | None = None


def get_settings() -> Settings:
    """Retourne l'instance Settings (singleton lazy)."""
    global _settings  # noqa: PLW0603
    if _settings is None:
        _settings = Settings()
    return _settings
