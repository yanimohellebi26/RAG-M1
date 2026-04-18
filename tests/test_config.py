"""Tests pour le module config."""

from rag_m1.config import Settings, get_settings


def test_settings_defaults():
    """Vérifie les valeurs par défaut."""
    settings = Settings()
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
