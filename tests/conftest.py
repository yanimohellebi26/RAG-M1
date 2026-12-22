"""Fixtures communes : configuration isolée et Qdrant en mémoire."""

import pytest
from qdrant_client import QdrantClient

import rag_m1.config as config
from rag_m1.ingestion import vectorstore


@pytest.fixture
def settings(monkeypatch):
    """Configuration de test : ni le .env local ni des vecteurs de 1024 dimensions."""
    test_settings = config.Settings(_env_file=None, embedding_dimension=3)
    monkeypatch.setattr(config, "_settings", test_settings)
    return test_settings


@pytest.fixture
def qdrant(settings, monkeypatch):
    """Client Qdrant en mémoire, à la place du serveur."""
    client = QdrantClient(":memory:")
    monkeypatch.setattr(vectorstore, "_client", client)
    return client
