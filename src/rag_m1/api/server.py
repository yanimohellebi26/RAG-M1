"""Serveur API FastAPI pour le système RAG-M1."""

from __future__ import annotations

import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncGenerator

import structlog
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from rag_m1.agents.orchestrator import InvalidRequestError, Orchestrator
from rag_m1.api.schemas import (
    AgentInfo,
    CourseInfoResponse,
    IndexRequest,
    IndexResponse,
    QueryRequest,
    QueryResponse,
    SourceInfo,
    SystemStatus,
)
from rag_m1.api.sessions import SessionStore
from rag_m1.config import get_settings
from rag_m1.courses import get_all_courses
from rag_m1.ingestion.pipeline import run_indexation
from rag_m1.ingestion.vectorstore import get_collection_info
from rag_m1.logging import setup_logging
from rag_m1.mcp.manager import MCPManager

logger = structlog.get_logger(__name__)

# Global state
orchestrator: Orchestrator | None = None  # liste des agents ; les questions passent par `sessions`
sessions = SessionStore()
mcp_manager: MCPManager | None = None


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Initialisation et nettoyage du serveur."""
    global orchestrator, mcp_manager

    setup_logging()
    logger.info("server_starting")

    orchestrator = Orchestrator()
    mcp_manager = MCPManager()

    logger.info("server_ready", agents=len(orchestrator.agents))
    yield

    # Cleanup
    from rag_m1.agents.llm_client import get_llm_client

    await get_llm_client().close()
    logger.info("server_stopped")


app = FastAPI(
    title="RAG-M1",
    description="Système RAG Multi-Agents pour Cours M1 Informatique",
    version="0.1.0",
    lifespan=lifespan,
)

# CORS pour le frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Endpoints ──────────────────────────────────────────────────────────────

@app.get("/")
async def root() -> dict:
    """Health check."""
    return {"status": "ok", "service": "rag-m1", "version": "0.1.0"}


@app.post("/query", response_model=QueryResponse)
async def query(request: QueryRequest) -> QueryResponse:
    """Interroge le système RAG multi-agents."""
    if orchestrator is None:
        raise HTTPException(status_code=503, detail="Système non initialisé")

    try:
        context = {}
        if request.course_filter:
            context["course_filter"] = request.course_filter
        if request.doc_type_filter:
            context["doc_type_filter"] = request.doc_type_filter

        # Sans session_id, le client en reçoit un nouveau, à renvoyer pour poursuivre
        session_id = request.session_id or uuid.uuid4().hex
        session = sessions.get(session_id)
        async with session.lock:
            response = await session.orchestrator.process(
                request.query, context, agent=request.agent
            )

        return QueryResponse(
            content=response.content,
            agent=response.agent_name,
            sources=[
                SourceInfo(
                    title=s.get("title", ""),
                    course=s.get("course", ""),
                    type=s.get("type", ""),
                    score=s.get("score", 0),
                )
                for s in response.sources
            ],
            metadata=response.metadata,
            session_id=session_id,
        )

    except InvalidRequestError as e:
        raise HTTPException(status_code=422, detail=str(e)) from e
    except Exception as e:
        logger.error("query_error", error=str(e), query=request.query[:100])
        raise HTTPException(status_code=500, detail=f"Erreur de traitement: {e}") from e


@app.post("/index", response_model=IndexResponse)
async def index(request: IndexRequest) -> IndexResponse:
    """Lance l'indexation des cours."""
    try:
        courses_dir = Path(request.courses_dir) if request.courses_dir else None
        stats = run_indexation(courses_dir=courses_dir, force=request.force)
        return IndexResponse(**stats)
    except Exception as e:
        logger.error("indexation_error", error=str(e))
        raise HTTPException(status_code=500, detail=f"Erreur d'indexation: {e}") from e


@app.get("/status", response_model=SystemStatus)
async def status() -> SystemStatus:
    """Retourne le status du système."""
    agents = []
    if orchestrator:
        agents = [
            AgentInfo(name=a.name, description=a.description)
            for a in orchestrator.agents.values()
        ]

    collection = get_collection_info()
    mcp_servers = mcp_manager.list_servers() if mcp_manager else []

    return SystemStatus(
        status="ready" if orchestrator else "initializing",
        agents=agents,
        collection=collection,
        mcp_servers=mcp_servers,
    )


@app.get("/courses", response_model=list[CourseInfoResponse])
async def list_courses() -> list[CourseInfoResponse]:
    """Liste toutes les matières M1."""
    return [
        CourseInfoResponse(
            code=c.code,
            name=c.name,
            name_fr=c.name_fr,
            directory=c.directory,
            keywords=c.keywords,
            description=c.description,
        )
        for c in get_all_courses()
    ]


@app.get("/agents", response_model=list[AgentInfo])
async def list_agents() -> list[AgentInfo]:
    """Liste tous les agents disponibles."""
    if orchestrator is None:
        return []
    return [
        AgentInfo(name=a.name, description=a.description)
        for a in orchestrator.agents.values()
    ]


def start_server() -> None:
    """Démarre le serveur API."""
    import uvicorn

    settings = get_settings()
    uvicorn.run(
        "rag_m1.api.server:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=True,
        log_level="info",
    )
