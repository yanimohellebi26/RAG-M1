# 🎓 RAG-M1 — Système RAG Multi-Agents pour Cours M1 Informatique

[![CI](https://github.com/yanimohellebi26/RAG-M1/actions/workflows/ci.yml/badge.svg)](https://github.com/yanimohellebi26/RAG-M1/actions/workflows/ci.yml)

Système intelligent de **Retrieval-Augmented Generation** multi-agents pour gérer, interroger et réviser les cours de Master 1 Informatique.

## 🏗️ Architecture

```
┌──────────────────────────────────────────────────────────┐
│                      CLI / API / Chat                     │
└──────────────────────┬───────────────────────────────────┘
                       │
┌──────────────────────▼───────────────────────────────────┐
│                    ORCHESTRATEUR                          │
│           (Routage intelligent des requêtes)              │
└──┬──────┬──────┬──────┬──────┬──────┬────────────────────┘
   │      │      │      │      │      │
┌──▼──┐┌──▼──┐┌──▼──┐┌──▼──┐┌──▼──┐┌──▼──┐
│ RAG ││Notes││Exos ││Mém. ││ Web ││Rech.│  ← Agents spécialisés
└──┬──┘└─────┘└─────┘└─────┘└─────┘└──┬──┘
   │                                   │
┌──▼──────────────────────────────────▼───┐
│          Retrieval Engine                │
│   Embed → Qdrant → Rerank (BGE-M3)     │
└──┬──────────────────────────────────────┘
   │
┌──▼──────────────────────────────────────┐
│          Document Pipeline               │
│   PDF/ZIP/TXT → Chunk → Embed → Store   │
└──┬──────────────────────────────────────┘
   │
┌──▼──────────────────────────────────────┐
│           Master1/ (139 fichiers)        │
│  Algo│AVD│Cloud│CWA│GL│IA│Log│SGD│SD   │
└─────────────────────────────────────────┘
```

## 📦 Installation

### Prérequis
- Python 3.11+
- GitHub Copilot CLI (installé et connecté)
- Docker (pour Qdrant)
- Node.js 18+ (pour les serveurs MCP)

### Installation rapide

```powershell
# Windows
.\setup.ps1

# Linux/macOS
chmod +x setup.sh && ./setup.sh
```

### Installation manuelle

```bash
# 1. Environnement virtuel
python -m venv .venv
.venv\Scripts\activate    # Windows
source .venv/bin/activate  # Linux/macOS

# 2. Dépendances
pip install -e ".[dev]"

# 2bis. Copilot CLI (si pas déjà fait)
# https://docs.github.com/en/copilot/how-tos/set-up/install-copilot-cli
copilot login

# 3. Configuration
cp .env.example .env
# Éditez .env avec vos clés API

# 4. Lancer Qdrant
docker compose up -d qdrant

# 5. Indexer les cours
rag-m1 index

# 6. Lancer le chat
rag-m1 chat
```

## 🚀 Utilisation

### CLI

```bash
# Indexer les cours
rag-m1 index
rag-m1 index --force  # Réindexation complète

# Mode conversation interactif
rag-m1 chat

# Question ponctuelle
rag-m1 ask "Explique l'algorithme de Dijkstra"
rag-m1 ask "Résume le chapitre sur MapReduce" --course SD

# Lancer le serveur API
rag-m1 serve

# Lister les matières
rag-m1 courses

# Status du système
rag-m1 status
```

### API REST

```bash
# Interroger le système
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query": "Comment fonctionne MongoDB aggregation pipeline?"}'

# Avec filtre matière
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query": "Explique les index", "course_filter": "SGD"}'

# Indexer
curl -X POST http://localhost:8000/index

# Status
curl http://localhost:8000/status
```

## 🤖 Agents

| Agent | Rôle | Commandes MCP |
|-------|------|---------------|
| **RAG** | Questions sur les cours | Filesystem, arXiv |
| **Notes** | Fiches de révision, résumés | Notion |
| **Exercices** | Entraînement, correction | — |
| **Mémoire** | Flashcards, quiz | Anki |
| **Web** | Projets Angular/TS | — |
| **Recherche** | Papers, documentation | arXiv, Brave, Context7 |

L'**orchestrateur** analyse chaque requête et la route vers le(s) agent(s) approprié(s).

## 📚 Matières couvertes

| Code | Matière | Répertoire |
|------|---------|------------|
| ALGO | Algorithmique & Prog. Fonctionnelle | `Algo/` |
| AVD | Analyse & Visualisation de Données | `AnalyseExplo/` |
| CLOUD | Réseaux & Cloud | `Cloud/` |
| CWA | Conception Web Avancée | `CWA/` |
| GL | Génie Logiciel | `GenieLog/` |
| IA | Intelligence Artificielle | `IA/` |
| LOG | Logique, Prolog & Logiques de Description | `Logique/` |
| SGBDG | SGBD Graphes | `SGBDGraphes/` |
| SGD | Systèmes de Gestion de Données | `SGD/` |
| SD | Systèmes Distribués | `SystDistri/` |

## 🔧 Stack technique

- **LLM** : Claude Sonnet 4.5 via GitHub Copilot SDK (Copilot CLI)
- **Embeddings** : BAAI/bge-m3 (1024 dim, multilingue)
- **Reranking** : BAAI/bge-reranker-v2-m3
- **Vector DB** : Qdrant
- **Framework** : LlamaIndex + FastAPI
- **MCP** : 7 serveurs configurés
- **CLI** : Typer + Rich

## 🏗️ Structure du projet

```
RAG-M1/
├── Master1/                 # Cours M1 (PDF, ZIP, TXT)
├── src/rag_m1/
│   ├── __init__.py
│   ├── config.py            # Configuration centralisée
│   ├── courses.py           # Métadonnées des matières
│   ├── logging.py           # Logging structuré
│   ├── cli.py               # Interface CLI
│   ├── agents/
│   │   ├── base.py          # Classe agent abstraite
│   │   ├── llm_client.py    # Client LLM unifié
│   │   ├── orchestrator.py  # Agent orchestrateur
│   │   ├── rag_agent.py     # Agent RAG
│   │   ├── notes_agent.py   # Agent Notes
│   │   ├── exercises_agent.py # Agent Exercices
│   │   ├── memory_agent.py  # Agent Mémoire
│   │   ├── web_agent.py     # Agent Web
│   │   └── research_agent.py # Agent Recherche
│   ├── ingestion/
│   │   ├── loader.py        # Chargement multi-format
│   │   ├── chunker.py       # Découpage intelligent
│   │   ├── embeddings.py    # BAAI/bge-m3
│   │   ├── vectorstore.py   # Interface Qdrant
│   │   └── pipeline.py      # Pipeline complète
│   ├── retrieval/
│   │   ├── engine.py        # Moteur de recherche
│   │   └── reranker.py      # Cross-encoder reranking
│   ├── mcp/
│   │   └── manager.py       # Gestionnaire MCP
│   └── api/
│       ├── schemas.py       # Schémas Pydantic
│       └── server.py        # Serveur FastAPI
├── tests/
├── mcp_servers.json         # Configuration MCP
├── docker-compose.yml       # Qdrant + API
├── Dockerfile
├── pyproject.toml
├── setup.ps1 / setup.sh
└── .env.example
```

## 🧪 Tests

La suite unitaire (`tests/`) couvre la configuration, les métadonnées des matières et
l'ingestion (classification des fichiers, découpage). Elle n'a besoin ni de Qdrant,
ni du LLM, ni des modèles d'embedding : une installation légère suffit.

```bash
# Installation légère (sans torch ni modèles BGE)
pip install --no-deps -e .
pip install -r requirements-test.txt

# Lancer les tests
pytest

# Ou, avec l'environnement complet (pip install -e ".[dev]")
pytest --cov=rag_m1
pytest -v tests/test_courses.py
```

## 📝 Exemples d'utilisation

```
Vous > Explique-moi la programmation dynamique avec un exemple
(rag) → Recherche dans les cours d'Algo → Réponse avec exemples et sources

Vous > Fais-moi une fiche de révision sur MongoDB
(notes) → Contexte RAG du cours SGD → Fiche structurée avec définitions, exemples

Vous > Propose-moi un exercice sur les graphes niveau difficile
(exercises) → Exercice personnalisé avec hints progressifs

Vous > Crée 10 flashcards sur les systèmes distribués
(memory) → Flashcards JSON prêtes pour Anki

Vous > Cherche des papers récents sur les transformers
(research) → Recherche arXiv → Résumés et liens avec le cours IA
```

## 📄 Licence

MIT
