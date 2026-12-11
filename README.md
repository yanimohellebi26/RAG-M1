# 🎓 RAG-M1 — Système RAG Multi-Agents pour Cours M1 Informatique

[![CI](https://github.com/yanimohellebi26/RAG-M1/actions/workflows/ci.yml/badge.svg)](https://github.com/yanimohellebi26/RAG-M1/actions/workflows/ci.yml)

Système de **Retrieval-Augmented Generation** multi-agents pour interroger et réviser les
cours de Master 1 Informatique. Un orchestrateur analyse chaque question, choisit un ou
plusieurs agents spécialisés (cours, fiches, exercices, flashcards, web, recherche), leur
fournit les extraits de cours pertinents retrouvés dans Qdrant, puis synthétise leurs réponses.

![Architecture de RAG-M1 : routage par LLM, six agents spécialisés, retrieval Qdrant avec re-ranking, indexation des cours](docs/architecture.png)

## 🔀 RAG-M1 et RAG-Master1

Les deux dépôts portent sur le même corpus (cours de M1) mais explorent deux architectures :

| | [RAG-Master1](https://github.com/yanimohellebi26/RAG-Master1) | **RAG-M1** (ce dépôt) |
|---|---|---|
| Architecture | un pipeline RAG unique | orchestrateur + 6 agents spécialisés |
| Routage | — | le LLM choisit l'agent principal, les agents de support et les filtres (matière, type de document) |
| LLM | OpenAI (gpt-4o-mini) ; Copilot SDK pour les outils visuels | GitHub Copilot SDK pour tous les appels (modèle configurable) |
| Base vectorielle | ChromaDB | Qdrant (Docker) |
| Recherche | réécriture de requête, hybride BM25 + sémantique, re-ranking | embeddings `BAAI/bge-m3` locaux + cross-encoder `BAAI/bge-reranker-v2-m3` |
| Interface | API Flask + frontend React | CLI (Typer + Rich) et API FastAPI, sans frontend |

En résumé, RAG-Master1 est l'assistant « produit » (interface web, évaluation) ; RAG-M1 est
l'expérimentation multi-agents, centrée sur le routage et la spécialisation des réponses.

## 🏗️ Architecture

```mermaid
flowchart TD
    U["Étudiant<br/>CLI rag-m1 ou API FastAPI"] --> R

    subgraph ORCH["Orchestrateur"]
        R["Routage (LLM)<br/>réponse JSON : agent principal, agents de support,<br/>besoin de contexte, filtre matière / type"]
        S["Synthèse (LLM)<br/>si plusieurs agents ont répondu"]
    end

    R -->|"needs_rag_context"| RET["Retrieval<br/>bge-m3 → Qdrant (top 20) → bge-reranker-v2-m3 (top 5)"]
    R --> AG
    RET -->|"extraits + sources"| AG

    subgraph AG["Agents spécialisés"]
        A1["rag<br/>questions de cours"]
        A2["notes<br/>fiches, résumés"]
        A3["exercises<br/>exercices, correction"]
        A4["memory<br/>flashcards, quiz"]
        A5["web<br/>Angular / TypeScript"]
        A6["research<br/>papers, documentation"]
    end

    AG --> S
    S --> OUT["Réponse + sources (matière, document, type, score)"]

    subgraph ING["Indexation (rag-m1 index)"]
        D["Master1/<br/>PDF, ZIP, TXT, CSV"] --> L["Chargement + classification<br/>cm, td, tp, exam, correction, project"]
        L --> C["Découpage (512 / 64)"] --> E["Embeddings bge-m3"] --> Q[("Qdrant")]
    end

    Q -.-> RET
```

### Déroulé d'une requête

1. **Routage** — `Orchestrator.route()` envoie la question au LLM avec un prompt de routage ;
   le LLM répond en JSON (`primary_agent`, `supporting_agents`, `needs_rag_context`,
   `course_filter`, `doc_type_filter`). Si le JSON est invalide, la requête retombe sur l'agent `rag`.
2. **Contexte** — si l'agent principal est `rag` ou si `needs_rag_context` est vrai, le moteur de
   retrieval encode la question (`bge-m3`), récupère 20 candidats dans Qdrant (filtrés par matière
   et type de document si demandé) et garde les 5 meilleurs après re-ranking.
3. **Agents** — l'agent principal répond avec ce contexte ; les agents de support éventuels aussi.
4. **Synthèse** — si plusieurs agents ont répondu, l'orchestrateur fusionne les réponses en une seule.
5. **Sources** — les 5 premiers extraits (matière, document, type, score) sont joints à la réponse.

### Exemple de session

Trace **illustrative** du flux ci-dessus (les contenus entre chevrons dépendent de vos documents
et du modèle ; ce n'est pas une sortie capturée) :

```text
$ rag-m1 ask "Fais-moi une fiche de révision sur le pipeline d'agrégation MongoDB"

# 1. Décision de routage (journalisée par l'orchestrateur)
{
  "primary_agent": "notes",
  "supporting_agents": [],
  "needs_rag_context": true,
  "course_filter": "SGD",
  "doc_type_filter": null,
  "reasoning": "Demande de fiche → notes, avec le contexte du cours SGD"
}

# 2. Retrieval : 20 candidats filtrés sur SGD → 5 extraits après re-ranking
# 3. Réponse de l'agent « notes »
╭──────────────────────────────╮
│ Agent: notes                 │
╰──────────────────────────────╯
<fiche structurée : définitions, étapes $match / $group / $project, exemples, pièges>

                 📎 Sources
┃ Matière                          ┃ Document ┃ Type ┃ Score ┃
│ Systèmes de Gestion de Données   │ <titre>  │ cm   │ <…>   │
│ Systèmes de Gestion de Données   │ <titre>  │ td   │ <…>   │
```

En mode conversation (`rag-m1 chat`), chaque réponse est précédée du nom de l'agent qui l'a
produite, par exemple `(notes)`, `(exercises)` ou `(orchestrator)` après une synthèse.

## 📦 Installation

### Prérequis
- Python 3.11+
- GitHub Copilot CLI installé et connecté (`copilot login`) : tous les appels LLM passent par le
  [GitHub Copilot SDK](https://docs.github.com/en/copilot/how-tos/set-up/install-copilot-cli)
- Docker (pour Qdrant)
- Vos propres supports de cours dans `Master1/` (non fournis : le dossier est ignoré par Git)

L'installation complète inclut PyTorch (dépendance de `sentence-transformers`) et le premier
lancement télécharge les modèles `BAAI/bge-m3` et `BAAI/bge-reranker-v2-m3` depuis
Hugging Face : prévoir plusieurs Go d'espace disque.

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
copilot login

# 3. Configuration (à faire avant docker compose : le fichier .env est monté dans le conteneur API)
cp .env.example .env

# 4. Lancer Qdrant
docker compose up -d qdrant

# 5. Indexer les cours (un sous-dossier par matière dans Master1/, voir le tableau des matières)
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

# Mode conversation interactif (commandes : agents, status, clear, quit)
rag-m1 chat

# Question ponctuelle
rag-m1 ask "Explique l'algorithme de Dijkstra"
rag-m1 ask "Résume le chapitre sur MapReduce" --course SD
rag-m1 ask "Propose un exercice sur les graphes" --agent exercises

# Lancer le serveur API
rag-m1 serve

# Lister les matières
rag-m1 courses

# Status du système (collection Qdrant, serveurs MCP déclarés)
rag-m1 status
```

Sortie réelle de `rag-m1 courses` (matières, répertoires attendus dans `Master1/` et
mots-clés utilisés pour détecter la matière d'une question) :

![Sortie de la commande rag-m1 courses](docs/cli-courses.svg)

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

# Status, matières, agents
curl http://localhost:8000/status
curl http://localhost:8000/courses
curl http://localhost:8000/agents
```

## 🤖 Agents

| Agent | Rôle | Serveurs MCP associés |
|-------|------|------------------------|
| **rag** | Questions sur le contenu des cours | filesystem, arxiv |
| **notes** | Fiches de révision, résumés | notion, filesystem |
| **exercises** | Exercices, correction de code | filesystem |
| **memory** | Flashcards, quiz | anki |
| **web** | Projets Angular/TypeScript | filesystem |
| **research** | Papers, documentation | arxiv, brave-search, context7 |

L'**orchestrateur** analyse chaque requête et la route vers le(s) agent(s) approprié(s).

**État de l'intégration MCP.** `mcp_servers.json` déclare 7 serveurs (filesystem, Brave Search,
Notion, arXiv, Context7, Anki, sequential-thinking) et `MCPManager` les charge, résout les
variables d'environnement et les affiche dans `rag-m1 status` et `GET /status`. Les agents ne
les appellent pas encore : le client LLM actuel n'expose pas d'outils. La colonne ci-dessus
correspond au mapping prévu dans `MCPManager.get_tools_for_agent()`.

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

- **LLM** : GitHub Copilot SDK (via Copilot CLI) ; modèle réglable par `LLM_MODEL`
  (défaut : `claude-sonnet-4-20250514`)
- **Embeddings** : `BAAI/bge-m3` (1024 dimensions, multilingue) via `sentence-transformers`
- **Re-ranking** : cross-encoder `BAAI/bge-reranker-v2-m3`
- **Vector DB** : Qdrant (`qdrant-client`)
- **Ingestion** : PyMuPDF (PDF), archives ZIP, TXT, CSV ; découpage maison
- **API** : FastAPI + Uvicorn
- **CLI** : Typer + Rich
- **MCP** : 7 serveurs déclarés (voir ci-dessus)

## 🏗️ Structure du projet

```
RAG-M1/
├── Master1/                 # Vos cours (PDF, ZIP, TXT) — non versionné
├── src/rag_m1/
│   ├── config.py            # Configuration centralisée (.env)
│   ├── courses.py           # Métadonnées des matières, détection par mots-clés
│   ├── logging.py           # Logging structuré
│   ├── cli.py               # Interface CLI
│   ├── agents/
│   │   ├── base.py          # Classe agent abstraite
│   │   ├── llm_client.py    # Client LLM (GitHub Copilot SDK)
│   │   ├── orchestrator.py  # Routage + synthèse
│   │   ├── rag_agent.py     # Agent RAG
│   │   ├── notes_agent.py   # Agent Notes
│   │   ├── exercises_agent.py # Agent Exercices
│   │   ├── memory_agent.py  # Agent Mémoire
│   │   ├── web_agent.py     # Agent Web
│   │   └── research_agent.py # Agent Recherche
│   ├── ingestion/
│   │   ├── loader.py        # Chargement multi-format + classification
│   │   ├── chunker.py       # Découpage avec recouvrement
│   │   ├── embeddings.py    # BAAI/bge-m3
│   │   ├── vectorstore.py   # Interface Qdrant
│   │   └── pipeline.py      # Pipeline complète
│   ├── retrieval/
│   │   ├── engine.py        # Embedding → Qdrant → re-ranking
│   │   └── reranker.py      # Cross-encoder
│   ├── mcp/
│   │   └── manager.py       # Chargement de mcp_servers.json
│   └── api/
│       ├── schemas.py       # Schémas Pydantic
│       └── server.py        # Serveur FastAPI
├── tests/
├── mcp_servers.json         # Configuration MCP
├── docker-compose.yml       # Qdrant + API
├── Dockerfile
├── pyproject.toml
├── requirements-test.txt    # Dépendances légères pour les tests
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

## 📄 Licence

[MIT](LICENSE). La licence couvre le code du dépôt, pas les supports de cours que vous
placez dans `Master1/`.
