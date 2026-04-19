# RAG-M1 — Multi-Agent RAG for University Courses

## Tagline
Multi-agent RAG system with specialized agents for searching 139 Master 1 CS lecture files across 9 subjects.

## Description
A multi-agent Retrieval-Augmented Generation system with specialized agents (RAG, notes, exercises, web search, research) orchestrated to answer questions from Master 1 Computer Science lecture materials. Processes 139 course files across 9 subjects through a document pipeline (PDF/ZIP/TXT → chunk → embed → Qdrant), with advanced retrieval using BGE-M3 reranking.

## Motivation
Providing intelligent, intent-aware search over university course materials — far beyond keyword search in PDFs. Each agent specializes in a different type of academic query.

## Tech Stack
- **Backend**: Python 3.11+, FastAPI, Typer (CLI)
- **AI/ML**: LlamaIndex, BGE-M3 (reranking), Sentence-Transformers, HuggingFace
- **Database**: Qdrant (vector DB)
- **Integrations**: GitHub Copilot SDK, MCP servers
- **Document Processing**: PyMuPDF
- **DevOps**: Docker

## Key Features
- Multi-agent architecture: RAG, Notes, Exercises, Memory, Web, Research agents
- Advanced retrieval: Embed → Qdrant vector store → BGE-M3 reranking
- Document pipeline: PDF/ZIP/TXT → chunk → embed → store (139 files, 9 subjects)
- CLI interface (`rag-m1 chat`, `rag-m1 ask`) + FastAPI web API
- MCP server integration for extensibility

## Skills Demonstrated
- Multi-agent system design
- Advanced RAG pipeline (embedding, reranking, hybrid search)
- Vector database management (Qdrant)
- Document processing at scale
- CLI and API dual interface design

## Category
`AI/ML` · `RAG` · `Multi-Agent` · `EdTech`

## Status
In Progress

## Complexity
⭐⭐⭐⭐⭐ Advanced

## Links
- GitHub: https://github.com/yanimohellebi26/RAG-M1
