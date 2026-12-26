# 🎓 RAG-M1 — Système RAG Multi-Agents pour Cours M1 Informatique

[![CI](https://github.com/yanimohellebi26/RAG-M1/actions/workflows/ci.yml/badge.svg)](https://github.com/yanimohellebi26/RAG-M1/actions/workflows/ci.yml)

> **In English.** The multi-agent version of a course assistant: an LLM orchestrator hands each question to one of six specialised agents (course, notes, exercises, quizzes, Angular, research), over bge-m3 embeddings in Qdrant with re-ranking. On 72 requests judged blind by another model, it does no better than a single prompt: 29 wins against 31, with 12 ties. The agents have no online tool: the research agent now says so and gives no reference it cannot trace to the question or the course files. The simpler [RAG-Master1](https://github.com/yanimohellebi26/RAG-Master1) is therefore the one to start from. The course files are not published, and this version has no online demo.

Système de **Retrieval-Augmented Generation** multi-agents pour interroger et réviser les
cours de Master 1 Informatique. Un orchestrateur analyse chaque question, choisit un ou
plusieurs agents spécialisés (cours, fiches, exercices, flashcards, web, recherche), leur
fournit les extraits de cours pertinents retrouvés dans Qdrant, puis synthétise leurs réponses.

![Architecture de RAG-M1 : routage par LLM, six agents spécialisés, retrieval Qdrant avec re-ranking, indexation des cours](docs/architecture.png)

## 🔀 RAG-M1 et RAG-Master1

**Lequel choisir ?** RAG-Master1 dans la plupart des cas : sur 72 demandes jugées à l'aveugle, les six
agents ne font pas mieux qu'un seul prompt (29 préférences contre 31, 12 égalités), pour 3,7 fois plus
d'appels et une réponse en 16,8 s au lieu de 5,1 s. RAG-M1 garde un intérêt pour les fiches (8 contre 3) ;
pour une question de cours, le prompt unique l'emporte 10 fois sur 12. Ces sous-groupes ne comptent que
12 demandes chacun. Le juge préférait aussi RAG-M1 pour la recherche documentaire (8 contre 2), mais
plusieurs articles cités n'existent pas : ce score ne dit rien de la fiabilité des sources. Détail
dans [Évaluation](#-évaluation).

Les deux dépôts portent sur le même corpus (cours de M1) mais explorent deux architectures :

| | [RAG-Master1](https://github.com/yanimohellebi26/RAG-Master1) | **RAG-M1** (ce dépôt) |
|---|---|---|
| Architecture | un pipeline RAG unique | orchestrateur + 6 agents spécialisés |
| Routage | — | le LLM choisit l'agent principal, les agents de support et les filtres (matière, type de document) |
| LLM | Gemini via Vertex AI, ou OpenAI ; Copilot SDK pour les outils visuels | Gemini via Vertex AI, OpenAI (ou API compatible), ou GitHub Copilot CLI |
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
        L --> C["Découpage<br/>512 caractères, recouvrement 64"] --> E["Embeddings bge-m3"] --> Q[("Qdrant")]
    end

    Q -.-> RET
```

### Déroulé d'une requête

1. **Routage** — `Orchestrator.route()` envoie la question au LLM avec un prompt de routage ;
   le LLM répond en JSON (`primary_agent`, `supporting_agents`, `needs_rag_context`,
   `course_filter`, `doc_type_filter`). Si le JSON est invalide, la requête retombe sur l'agent `rag`.
2. **Contexte** — si l'agent principal est `rag` ou si `needs_rag_context` est vrai, le moteur de
   retrieval encode la question (`bge-m3`), récupère 20 candidats dans Qdrant (filtrés par matière
   et type de document) et garde les 5 meilleurs après re-ranking. Un filtre choisi par
   l'utilisateur prime sur celui du routeur. Le type de document proposé par le routeur ne sert que
   si la question demande ces documents (« le TD », « les annales ») ; « un exercice niveau examen »
   ou « mon projet » ne suffisent pas. Si un filtre deviné ne laisse aucun extrait, la recherche est
   refaite sans lui.
3. **Agents** — l'agent principal répond avec ce contexte ; les agents de support éventuels aussi.
   Un agent imposé (`--agent`, champ `agent` de l'API) saute le routage mais reçoit les mêmes
   extraits de cours.
4. **Synthèse** — si plusieurs agents ont répondu, l'orchestrateur fusionne les réponses en une seule.
5. **Sources** — les 5 premiers extraits (matière, document, type, score) sont joints à la réponse.

### Découpage et indexation

Les passages font au plus `CHUNK_SIZE` **caractères** (512 par défaut, pas des tokens) et reprennent
jusqu'à `CHUNK_OVERLAP` caractères (64) du passage précédent. Un texte trop long est coupé aux
paragraphes, puis aux lignes, aux phrases et aux mots. L'identifiant d'un passage dépend de son
fichier et de sa position, et les anciens passages d'un fichier sont supprimés avant sa
réinsertion : relancer `rag-m1 index` ne crée ni doublon ni passage périmé.

### Exemple de session

Sortie réelle du 24 décembre 2026, coupée aux « […] », avec le corpus de l'évaluation (articles de
Wikipédia) et Gemini 3.5 Flash. L'orchestrateur a fait travailler les agents `notes` et `rag`, puis
a fusionné leurs réponses :

```text
$ rag-m1 ask "Fais une fiche sur les clauses de Horn"

╭──────────────────────────────────────────────────────────────────────────────────────────────╮
│ Agent: orchestrator                                                                          │
╰──────────────────────────────────────────────────────────────────────────────────────────────╯
[…]
               📝 FICHE DE RÉVISION : Les Clauses de Horn & Programmation Logique

B. La Clause de Horn

Une clause de Horn est une clause contenant au plus un littéral positif (non nié). On distingue
trois types de clauses de Horn :
[…]
A. Complexité algorithmique : Le problème HORN-SAT

 • Alors que le problème de satisfaisabilité général (SAT) est NP-complet, le problème HORN-SAT
   (déterminer si un ensemble de clauses de Horn est satisfaisable) est résoluble en temps
   linéaire : $\mathcal{O}(N)$ où $N$ est la taille de la formule.
[…]
                                    📎 Sources
┏━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━┳━━━━━━━┓
┃ Matière                                   ┃ Document             ┃ Type ┃ Score ┃
┡━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━╇━━━━━━━┩
│ Logique, Prolog & Logiques de Description │ negation_par_l_echec │ cm   │ 0.000 │
[…]
└───────────────────────────────────────────┴──────────────────────┴──────┴───────┘
```

Cette sortie montre aussi un défaut, corrigé depuis : l'article « clause_de_horn » est dans le
corpus, mais le routeur avait limité la recherche aux documents de type `cm`, dont il ne fait pas
partie. D'où une source voisine et un score nul. Le type proposé par le routeur est maintenant ignoré
quand la question ne le demande pas (voir les limites de l'[évaluation](#-évaluation)).

En mode conversation (`rag-m1 chat`), chaque réponse est précédée du nom de l'agent qui l'a
produite, par exemple `(notes)`, `(exercises)` ou `(orchestrator)` après une synthèse.

## 📦 Installation

### Prérequis
- Python 3.11+
- Un fournisseur LLM (voir ci-dessous) : une clé Vertex AI ou OpenAI, ou la Copilot CLI connectée
- Docker (pour Qdrant)
- Vos propres supports de cours dans `Master1/` (non fournis : le dossier est ignoré par Git)

L'installation complète inclut PyTorch (dépendance de `sentence-transformers`) et le premier
lancement télécharge les modèles `BAAI/bge-m3` et `BAAI/bge-reranker-v2-m3` depuis
Hugging Face : prévoir plusieurs Go d'espace disque.

### Fournisseur LLM

`LLM_PROVIDER` choisit le fournisseur dans `.env`. Laissé vide, il est déduit des clés présentes,
dans l'ordre du tableau. `LLM_MODEL` remplace le modèle par défaut.

| `LLM_PROVIDER` | Variables | Modèle par défaut | Température |
|---|---|---|---|
| `vertex` | `VERTEX_API_KEY`, `VERTEX_PROJECT` | `gemini-3.5-flash` | transmise |
| `openai` | `OPENAI_API_KEY` ; `OPENAI_BASE_URL` pour une API compatible | `gpt-4o-mini` | transmise |
| `copilot` | aucune : [Copilot CLI](https://docs.github.com/en/copilot/how-tos/set-up/install-copilot-cli) connectée par `copilot login` | celui du compte | non réglable |

L'indexation et la recherche tournent en local et ne demandent aucune clé ; sans fournisseur,
seules les réponses des agents échouent.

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

# 3. Configuration : ajouter la clé du fournisseur LLM (ou lancer `copilot login`).
#    À faire avant docker compose : le fichier .env est monté dans le conteneur API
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
rag-m1 index          # Met à jour les fichiers présents, sans doublon
rag-m1 index --force  # Repart de zéro (nécessaire pour oublier un fichier supprimé)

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

# Poursuivre une conversation : renvoyer le session_id reçu dans la réponse précédente
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query": "Donne un exemple", "agent": "rag", "session_id": "<session_id reçu>"}'

# Indexer le dossier COURSES_DIR (l'API reste disponible ; 409 si une indexation est en cours)
curl -X POST http://localhost:8000/index

# Status, matières, agents
curl http://localhost:8000/status
curl http://localhost:8000/courses
curl http://localhost:8000/agents
```

Chaque session a son propre historique, gardé en mémoire (200 sessions au plus, perdues au
redémarrage). L'API n'a pas d'authentification : elle est faite pour un usage local. Elle écoute donc
sur `127.0.0.1` (Docker publie aussi ses ports sur cette adresse) et refuse les requêtes envoyées par
la page d'un autre site.

## 🤖 Agents

| Agent | Rôle | Serveurs MCP associés |
|-------|------|------------------------|
| **rag** | Questions sur le contenu des cours | filesystem, arxiv |
| **notes** | Fiches de révision, résumés | notion, filesystem |
| **exercises** | Exercices, correction de code | filesystem |
| **memory** | Flashcards, quiz | anki |
| **web** | Projets Angular/TypeScript | filesystem |
| **research** | Notions, comparatifs, mots-clés pour chercher des articles ou une documentation | arxiv, brave-search, context7 |

L'**orchestrateur** analyse chaque requête et la route vers le(s) agent(s) approprié(s).

**État de l'intégration MCP.** `mcp_servers.json` déclare 7 serveurs (filesystem, Brave Search,
Notion, arXiv, Context7, Anki, sequential-thinking) et `MCPManager` les charge, résout les
variables d'environnement et les affiche dans `rag-m1 status` et `GET /status`. Les agents ne
les appellent pas encore : le client LLM actuel n'expose pas d'outils. La colonne ci-dessus
correspond au mapping prévu dans `MCPManager.get_tools_for_agent()`.

L'agent `research` n'a donc pas accès à arXiv ni au web. Sa consigne lui fait dire qu'il ne peut pas
chercher d'articles et lui interdit d'en citer de mémoire ; le code retire en plus de ses réponses
les liens, DOI et numéros arXiv absents de la question et des extraits de cours
(`agents/references.py`). Un titre ou un auteur cité sans identifiant échapperait à ce contrôle.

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

- **LLM** : Gemini via Vertex AI, OpenAI ou API compatible, GitHub Copilot SDK (via Copilot CLI)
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
│   │   ├── llm_client.py    # Client LLM (Vertex AI, OpenAI, Copilot)
│   │   ├── orchestrator.py  # Routage + synthèse
│   │   ├── rag_agent.py     # Agent RAG
│   │   ├── notes_agent.py   # Agent Notes
│   │   ├── exercises_agent.py # Agent Exercices
│   │   ├── memory_agent.py  # Agent Mémoire
│   │   ├── web_agent.py     # Agent Web
│   │   ├── references.py    # Retrait des références non vérifiées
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
│       ├── sessions.py      # Un historique par session
│       └── server.py        # Serveur FastAPI
├── evaluation/              # Requêtes étiquetées, mesures, résultats bruts, rapport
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

La suite (`tests/`) couvre la configuration, l'ingestion, la recherche dans Qdrant, le client LLM,
le routage et l'API. Qdrant y tourne en mémoire, le LLM et les modèles BGE sont remplacés par des
doublures : ni serveur, ni clé, ni torch, une installation légère suffit. La CI construit aussi
l'image Docker, démarre la pile complète (Qdrant + API), interroge `GET /status` et relance les
tests dans l'image.

```bash
# Installation légère (sans torch ni modèles BGE)
pip install --no-deps -e .
pip install -r requirements-test.txt

# Lancer les tests
pytest

# Ou, avec l'environnement complet (pip install -e ".[dev]")
pytest --cov=rag_m1
pytest -v tests/test_courses.py

# Routage de 5 questions par le vrai LLM configuré dans .env (exclu par défaut)
pytest -m live -s
```

## 📊 Évaluation

Ce que mesure `evaluation/` : le routeur choisit-il le bon agent, le re-ranking aide-t-il, et les
six agents font-ils mieux qu'un seul prompt RAG avec la même recherche et le même LLM ?

**En bref** : le routeur choisit toujours le bon agent sur ces requêtes, le re-ranking n'aide pas, et
les six agents ne font pas mieux qu'un seul prompt, pour 3,7 fois plus d'appels et une latence
triplée. Ils sont préférés pour les fiches, pas pour les questions de cours. Le juge les préfère aussi
pour la recherche documentaire, mais ils y citent des articles qui n'existent pas.

<!-- EVALUATION:DEBUT -->

#### Routage

Modèle : `vertex/gemini-3.5-flash`, température 0. 72 requêtes étiquetées, 12 par agent (90 appels, 81866 tokens ; 1.2 s par décision en médiane).

| Routeur | Bon agent principal | IC à 95 % |
|---|---|---|
| LLM (RAG-M1) | 100 % (72/72) | [95 ; 100] |
| Règle par mots-clés | 56 % (40/72) | [44 ; 66] |
| Toujours le même agent | 17 % (12/72) | [10 ; 27] |

| Formulation | LLM | Mots-clés |
|---|---|---|
| directe (« fais une fiche ») | 36/36 | 33/36 |
| indirecte (« une page à relire ») | 36/36 | 7/36 |

Filtre matière : 64/72 corrects, 4 vers une autre matière, 4 sans filtre.

Filtre de type : proposé par le LLM pour 28 requêtes sur 72, appliqué à la recherche pour 0 (il faut que la question demande ces documents).

18 autres demandes, écrites pour ce filtre :

| Demande | Type proposé par le LLM | Type appliqué |
|---|---|---|
| vise un type de document (« le corrigé du TD ») : bon type | 9/9 | 9/9 |
| n'en vise pas (« réviser mon partiel ») : filtre à tort | 6/9 | 0/9 |

Matrice de confusion du LLM (lignes : agent attendu ; colonnes : agent choisi) :

| | rag | notes | exercises | memory | web | research |
|---|---|---|---|---|---|---|
| **rag** | 12 | · | · | · | · | · |
| **notes** | · | 12 | · | · | · | · |
| **exercises** | · | · | 12 | · | · | · |
| **memory** | · | · | · | 12 | · | · |
| **web** | · | · | · | · | 12 | · |
| **research** | · | · | · | · | · | 12 |

#### Recherche, avec et sans re-ranking

60 questions annotées de RAG-Master1, 82 articles, 2379 passages de 512 caractères au plus ; 60/60 réponses retrouvables (un extrait contient au moins la moitié du passage annoté).

| Rappel@5 | Bon passage | IC à 95 % | Bon document | IC à 95 % |
|---|---|---|---|---|
| `BAAI/bge-m3` seul | 77 % (46/60) | [65 ; 86] | 98 % (59/60) | [91 ; 100] |
| puis `BAAI/bge-reranker-v2-m3` | 75 % (45/60) | [63 ; 84] | 98 % (59/60) | [91 ; 100] |

#### Multi-agents contre un seul prompt RAG

Réponses : `vertex/gemini-3.5-flash` ; juge : `vertex/gemini-3.8-flash`. 72 requêtes, jugées deux fois à l'aveugle avec les réponses échangées ; un système ne gagne que si les deux jugements le désignent. 0 jugement(s) illisible(s), comptés comme égalité.

| Multi-agents préféré | Prompt unique préféré | Égalité | Écart (IC à 95 %) |
|---|---|---|---|
| 29 | 31 | 12 | -3 points [-25 ; +18] |

| Système | Appels LLM (moyenne) | Tokens (moyenne) | Latence médiane |
|---|---|---|---|
| Multi-agents | 3.7 | 7918 | 16.8 s |
| Prompt unique | 1.0 | 1790 | 5.1 s |

Un premier jugement donnait 37 / 21 / 14. Il est écarté : sa consigne ne disait pas que les réponses citent des extraits de cours, et le juge prenait souvent ces citations pour des inventions. Les mêmes réponses ont été rejugées avec une consigne qui le précise ; les deux séries sont dans `evaluation/results/answers.json`.

| Agent attendu | Multi-agents | Prompt unique | Égalité |
|---|---|---|---|
| rag | 0 | 10 | 2 |
| notes | 8 | 3 | 1 |
| exercises | 4 | 6 | 2 |
| memory | 7 | 4 | 1 |
| web | 2 | 6 | 4 |
| research | 8 | 2 | 2 |

Références citées dans les 12 réponses « research », contrôlées le 25 décembre 2026 avec arXiv, Crossref et les adresses données :

| Système | Réponses touchées | Article introuvable | Référence erronée | Lien mort |
|---|---|---|---|---|
| Multi-agents | 7/12 | 5 | 5 | 2 |
| Prompt unique | 1/12 | 2 | 1 | 0 |

<!-- EVALUATION:FIN -->

**Limites.**

- L'agent `research` citait de mémoire. Le contrôle des références le montre, et le juge ne l'a relevé
  qu'en partie, faute de pouvoir les vérifier. Chaque référence fausse est décrite dans
  `evaluation/results/answers.json` (`reference_check`), à côté des réponses laissées telles quelles.
  L'agent ne donne plus de référence non vérifiée, et la comparaison n'a pas été refaite depuis.
- Les 72 requêtes et leurs étiquettes (`evaluation/requests.json`) ont été rédigées par un LLM
  (Claude) à partir du rôle des agents, avant tout essai. Elles sont donc plus nettes que de
  vraies demandes d'étudiants : le score du routeur est un plafond, pas une prévision.
- Les étiquettes de matière suivent les dossiers du corpus, qui range le SQL dans SGD alors que
  l'application décrit SGD comme un cours sur MongoDB : une partie des écarts de filtre vient de là.
- La règle par mots-clés ne connaît que les mots du prompt de routage : c'est un point de
  comparaison simple, pas le meilleur routeur sans LLM possible.
- Un défaut pénalise le multi-agents : le routeur devine un type de document alors que sa consigne
  le réserve aux demandes explicites. En rejouant le routage, c'est le cas de 27 requêtes sur 72,
  dont 8 des 12 questions de cours. Or ce type est déduit du nom du fichier : 71 des 82 articles
  étaient classés `other`, donc cachés par le filtre. Le prompt unique, sans filtre, n'est pas touché.
  Le défaut est corrigé depuis, en deux fois. Le 25 décembre, le filtre n'a plus servi que si la
  question nommait le type : il restait 2 requêtes, « un exercice niveau examen » et « au partiel »,
  qui ne demandent pourtant pas d'annales. Le 26, la règle exige que ces documents soient demandés :
  plus aucune des 72 requêtes n'est filtrée. Le nom du fichier n'est plus mal lu non plus
  (« moustaches » passait pour un cours à cause de « ch »). Les 18 demandes ajoutées pour ce filtre ont
  été écrites en même temps que la règle : elles vérifient qu'elle fait ce qui est prévu, elles
  n'estiment pas son taux d'erreur. Le routage a été remesuré ; la comparaison des réponses ne l'a pas
  été, et ses chiffres sont ceux d'avant la correction.
- Le filtre de matière deviné par le routeur, lui, reste appliqué. Quand il se trompe de matière, le bon
  article est caché, sauf si la recherche ne rend rien.
- Le juge est un LLM (Gemini), de la même famille que celui qui répond. Il ne remplace pas des
  étudiants, et personne n'a relu ses verdicts un par un.
- Les latences sont indicatives : bge-m3 et le re-ranker tournaient sur un GPU distant partagé avec
  d'autres calculs, à travers un tunnel SSH. Les deux systèmes passaient par le même chemin.
- Le corpus (articles de Wikipédia) n'est pas un vrai cours de M1 et couvre mal Angular et MongoDB.

**Relancer.** Les résultats bruts sont dans `evaluation/results/` ; les tableaux ci-dessus en sont
tirés par `python -m evaluation.report`. Le corpus et les questions annotées viennent de
[RAG-Master1](https://github.com/yanimohellebi26/RAG-Master1) (Wikipédia, CC BY-SA).

```bash
git clone https://github.com/yanimohellebi26/RAG-Master1 ../RAG-Master1
python -m evaluation.run routing                                          # LLM seul
python -m evaluation.run retrieval --corpus ../RAG-Master1/evaluation     # modèles BGE seuls
python -m evaluation.run answers --corpus ../RAG-Master1/evaluation       # système complet
python -m evaluation.report

# Modèles BGE sur une machine à GPU, clé du LLM gardée sur la vôtre
python -m evaluation.serve_models --port 8100                             # sur la machine à GPU
ssh -N -L 8100:127.0.0.1:8100 machine-gpu                                 # sur la vôtre
python -m evaluation.run answers --corpus ../RAG-Master1/evaluation --models-url http://127.0.0.1:8100

# Essai rapide, sans torch ni modèles BGE ; n'écrase jamais les résultats publiés
python -m evaluation.run answers --corpus ../RAG-Master1/evaluation --lexical --limit 1
python -m evaluation.report --trial
```

## 📄 Licence

[MIT](LICENSE). La licence couvre le code du dépôt, pas les supports de cours que vous
placez dans `Master1/`.
