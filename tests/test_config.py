"""Tests pour le module config."""

from rag_m1.config import Settings, get_settings


def test_settings_defaults(monkeypatch):
    """Vérifie les valeurs par défaut, sans le .env local ni l'environnement (Docker)."""
    for name in Settings.model_fields:
        monkeypatch.delenv(name.upper(), raising=False)
    settings = Settings(_env_file=None)
    assert settings.embedding_model == "BAAI/bge-m3"
    assert settings.embedding_dimension == 1024
    assert settings.qdrant_host == "localhost"
    assert settings.qdrant_port == 6333
    assert settings.chunk_size == 512
    assert settings.chunk_overlap == 64
    assert settings.llm_temperature == 0.1


def test_get_settings_singleton():
    """Vérifie que get_settings retourne toujours la même instance."""
    s1 = get_settings()
    s2 = get_settings()
    assert s1 is s2
