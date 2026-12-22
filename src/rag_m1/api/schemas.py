"""Schémas Pydantic pour l'API."""

from __future__ import annotations

from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    """Requête utilisateur."""

    query: str = Field(..., min_length=1, max_length=5000, description="Question de l'étudiant")
    course_filter: str | None = Field(None, description="Code matière pour filtrer (ALGO, AVD, etc.)")
    doc_type_filter: str | None = Field(None, description="Type de document (cm, td, tp, exam, correction)")
    agent: str | None = Field(None, description="Agent à utiliser, sans passer par le routage LLM")
    session_id: str | None = Field(
        None,
        max_length=100,
        description="Session à poursuivre (absent : une nouvelle est créée et renvoyée)",
    )


class SourceInfo(BaseModel):
    """Information sur une source."""

    title: str = ""
    course: str = ""
    doc_type: str = Field("", alias="type")
    score: float = 0.0


class QueryResponse(BaseModel):
    """Réponse du système."""

    content: str
    agent: str
    sources: list[SourceInfo] = []
    metadata: dict = {}
    session_id: str | None = None


class IndexRequest(BaseModel):
    """Requête d'indexation."""

    force: bool = Field(False, description="Forcer la réindexation complète")
    courses_dir: str | None = Field(None, description="Répertoire des cours (défaut: config)")


class IndexResponse(BaseModel):
    """Résultat de l'indexation."""

    documents: int
    chunks: int
    points: int
    status: str = "success"


class AgentInfo(BaseModel):
    """Information sur un agent."""

    name: str
    description: str


class SystemStatus(BaseModel):
    """Status du système."""

    status: str
    agents: list[AgentInfo]
    collection: dict
    mcp_servers: list[dict]


class CourseInfoResponse(BaseModel):
    """Information sur une matière."""

    code: str
    name: str
    name_fr: str
    directory: str
    keywords: list[str]
    description: str
