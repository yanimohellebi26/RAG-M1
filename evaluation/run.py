"""Lance l'évaluation et écrit les résultats bruts dans evaluation/results/.

    python -m evaluation.run routing                      # LLM seul (90 appels)
    python -m evaluation.run retrieval --corpus DOSSIER   # bge-m3 et re-ranker, sans LLM
    python -m evaluation.run answers --corpus DOSSIER     # tout le système (~500 appels)

DOSSIER est le dossier `evaluation` d'un clone de RAG-Master1, qui publie le corpus
(articles de Wikipédia) et les questions annotées. Qdrant tourne en mémoire.

`answers` reprend là où il s'est arrêté. `--lexical` remplace les modèles BGE par un sac
de mots : il sert à essayer le script sans torch, et ses résultats, écrits à part, ne
mesurent pas le système. `--models-url` appelle les modèles servis par une machine à GPU
(`evaluation.serve_models`) : la clé du LLM reste sur la machine qui lance l'évaluation.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import re
import time
import zlib
from collections import Counter
from contextvars import ContextVar
from pathlib import Path
from typing import Any

import httpx
import structlog
from qdrant_client import QdrantClient

from evaluation.metrics import combine_verdicts, covers_passage, keyword_agent
from rag_m1.agents import llm_client
from rag_m1.agents.llm_client import LLMClient, resolve_provider
from rag_m1.agents.orchestrator import Orchestrator
from rag_m1.config import Settings, get_settings
from rag_m1.ingestion import embeddings, vectorstore
from rag_m1.ingestion.pipeline import run_indexation
from rag_m1.retrieval import engine, reranker

HERE = Path(__file__).resolve().parent
REQUESTS_FILE = HERE / "requests.json"
TYPE_REQUESTS_FILE = HERE / "type_requests.json"
RESULTS_DIR = HERE / "results"

PARALLEL_CALLS = 8

# Un autre modèle que celui qui répond, mais de la même famille (voir les limites).
VERTEX_JUDGE = "gemini-3.8-flash"

SINGLE_PROMPT = """\
Tu es l'assistant d'un étudiant en Master 1 Informatique.

Réponds à sa demande, quelle qu'elle soit : explication, fiche, exercice, correction, quiz,
flashcards, code ou recherche documentaire. Appuie-toi sur les extraits de cours fournis et
cite-les ; s'ils ne suffisent pas, dis-le. Réponds en français, en Markdown."""

JUDGE_PROMPT = """\
Tu compares deux réponses à la demande d'un étudiant en Master 1 Informatique.

Critères, du plus au moins important :
1. la réponse fait ce qui est demandé (une fiche, un exercice, un quiz, une explication...) ;
2. elle est exacte, et n'invente ni source ni référence ;
3. elle est claire et utile pour réviser.

Les deux réponses s'appuient sur des extraits de cours que tu ne vois pas. Une mention comme
« Source 2 » ou « extrait 3 » y renvoie : ce n'est ni une invention, ni un mérite.

La longueur n'est pas un critère. En cas de qualité équivalente, réponds « tie ».

Réponds UNIQUEMENT avec un JSON : {"winner": "1" ou "2" ou "tie", "reason": "une phrase"}"""


# Consommation de la tâche en cours : reste juste quand plusieurs tâches tournent en parallèle
usage: ContextVar[Counter[str]] = ContextVar("usage")


class CountingLLM:
    """Client LLM qui ajoute ses appels et ses tokens à `usage`."""

    def __init__(self, client: LLMClient) -> None:
        self.client = client

    async def chat(self, messages: list[dict[str, str]], **options: Any) -> dict[str, Any]:
        result = await self.client.chat(messages, **options)
        counter = usage.get(None)
        if counter is not None:
            counter["calls"] += 1
            counter["tokens"] += (result.get("usage") or {}).get("total_tokens") or 0
        return result

    async def close(self) -> None:
        await self.client.close()


def model_name(settings: Settings) -> str:
    provider = resolve_provider(settings)
    default = {"vertex": settings.gemini_model, "openai": llm_client.DEFAULT_OPENAI_MODEL}
    return f"{provider}/{settings.llm_model or default.get(provider, 'modèle du compte')}"


def save(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


def load_requests(limit: int | None) -> list[dict]:
    """Requêtes étiquetées ; `limit` en prend autant de chaque agent."""
    requests = json.loads(REQUESTS_FILE.read_text(encoding="utf-8"))
    if limit is None:
        return requests
    seen: Counter[str] = Counter()
    kept = []
    for item in requests:
        seen[item["agent"]] += 1
        if seen[item["agent"]] <= limit:
            kept.append(item)
    return kept


# ── Recherche ─────────────────────────────────────────────────────────────


def lexical_vector(text: str, size: int) -> list[float]:
    """Sac de mots haché : remplace bge-m3 pour essayer le script sans torch."""
    vector = [0.0] * size
    for word in re.findall(r"\w{4,}", text.lower()):
        vector[zlib.crc32(word.encode()) % size] += 1.0
    norm = math.sqrt(sum(v * v for v in vector)) or 1.0
    return [v / norm for v in vector]


def use_lexical_models() -> None:
    """Remplace l'embedding et le re-ranker, chargés au premier appel."""

    class Vectors(list):
        def tolist(self) -> list:
            return list(self)

    class Encoder:
        def encode(self, texts: list[str], **_options: Any) -> Vectors:
            size = get_settings().embedding_dimension
            return Vectors(Vectors(lexical_vector(t, size)) for t in texts)

    class Reranker:
        def predict(self, pairs: list[tuple[str, str]]) -> list[float]:
            words = [[set(re.findall(r"\w{4,}", t.lower())) for t in pair] for pair in pairs]
            return [len(q & d) / (len(q) or 1) for q, d in words]

    get_settings().embedding_model = get_settings().reranker_model = "sac de mots (essai)"
    embeddings._model = Encoder()
    reranker._reranker = Reranker()


def use_remote_models(url: str) -> None:
    """Appelle les modèles BGE servis par `evaluation.serve_models` sur une autre machine."""

    def post(path: str, payload: list) -> list:
        response = httpx.post(f"{url.rstrip('/')}/{path}", json=payload, timeout=600)
        response.raise_for_status()
        return response.json()

    class Vectors(list):
        def tolist(self) -> list:
            return list(self)

    class Encoder:
        def encode(self, texts: list[str], **_options: Any) -> Vectors:
            vectors = Vectors()
            for start in range(0, len(texts), 256):
                vectors += [Vectors(v) for v in post("encode", texts[start : start + 256])]
            return vectors

    class Reranker:
        def predict(self, pairs: list[tuple[str, str]]) -> list[float]:
            return post("predict", pairs)

    embeddings._model = Encoder()
    reranker._reranker = Reranker()


def index_corpus(corpus: Path) -> dict:
    vectorstore._client = QdrantClient(":memory:")
    stats = run_indexation(corpus / "corpus")
    if not stats["points"]:
        raise SystemExit(f"Aucun document dans {corpus / 'corpus'}")
    return stats


def load_questions(corpus: Path) -> list[dict]:
    """Questions de RAG-Master1 dont la réponse est dans le corpus."""
    questions = []
    for path in sorted((corpus / "questions").glob("*.json")):
        questions += [q for q in json.loads(path.read_text(encoding="utf-8")) if q["answerable"]]
    return questions


def rank_of(question: dict, hits: list[dict], whole_document: bool = False) -> int | None:
    """Rang (à partir de 1) du premier extrait qui répond à la question."""
    source = question["source"]
    for rank, hit in enumerate(hits, 1):
        if hit["source"] == source["file"] and (
            whole_document or covers_passage(hit["text"], source["passage"])
        ):
            return rank
    return None


def run_retrieval(args: argparse.Namespace, results_dir: Path) -> None:
    stats = index_corpus(args.corpus)
    rows = []
    for question in load_questions(args.corpus)[: args.limit]:
        # 20 candidats, comme le système ; le re-ranker les reclasse tous
        query = question["question"]
        candidates = vectorstore.search_similar(embeddings.embed_query(query), top_k=20)
        reranked = reranker.rerank(query, candidates, top_n=20)
        rows.append({
            "id": question["id"],
            "vector_rank": rank_of(question, candidates),
            "reranked_rank": rank_of(question, reranked),
            "vector_document_rank": rank_of(question, candidates, whole_document=True),
            "reranked_document_rank": rank_of(question, reranked, whole_document=True),
        })
    settings = get_settings()

    # Plafond de la mesure : passages annotés que le découpage laisse retrouvables
    points, _ = vectorstore.get_qdrant_client().scroll(settings.qdrant_collection, limit=100_000)
    chunks = [p.payload for p in points]
    questions = {q["id"]: q for q in load_questions(args.corpus)}
    reachable = sum(rank_of(questions[row["id"]], chunks) is not None for row in rows)

    save(results_dir / "retrieval.json", {
        "reachable": reachable,
        "embedding": settings.embedding_model,
        "reranker": settings.reranker_model,
        "chunk_size": settings.chunk_size,
        "chunk_overlap": settings.chunk_overlap,
        "corpus": stats,
        "rows": rows,
    })


# ── Routage ───────────────────────────────────────────────────────────────


async def run_routing(args: argparse.Namespace, results_dir: Path) -> None:
    llm = CountingLLM(LLMClient())
    llm_client._llm_client = llm
    totals: Counter[str] = Counter()
    usage.set(totals)  # partagé par toutes les tâches lancées ci-dessous
    orchestrator = Orchestrator()  # route() ne garde aucun historique
    slots = asyncio.Semaphore(PARALLEL_CALLS)

    async def route(item: dict) -> dict:
        async with slots:
            start = time.perf_counter()
            decision = await orchestrator.route(item["request"])
            seconds = time.perf_counter() - start
        return {
            "id": item["id"],
            "expected": item["agent"],
            "expected_course": item["course"],
            "wording": item["wording"],
            "llm": decision["primary_agent"],
            "llm_course": decision["course_filter"],
            "llm_doc_type": decision["doc_type_filter"],
            "applied_doc_type": orchestrator._requested_doc_type(
                item["request"], decision["doc_type_filter"]
            ),
            "supporting": decision["supporting_agents"],
            "keywords": keyword_agent(item["request"]),
            "seconds": round(seconds, 3),
        }

    async def route_type(item: dict) -> dict:
        async with slots:
            decision = await orchestrator.route(item["request"])
        guessed = decision["doc_type_filter"]
        return {
            "id": item["id"],
            "expected_doc_type": item["doc_type"],
            "llm_doc_type": guessed,
            "applied_doc_type": orchestrator._requested_doc_type(item["request"], guessed),
        }

    rows = await asyncio.gather(*(route(item) for item in load_requests(args.limit)))
    # Demandes qui portent sur un type de document, ou qui en ont seulement l'air
    type_items = json.loads(TYPE_REQUESTS_FILE.read_text(encoding="utf-8"))[: args.limit]
    type_rows = await asyncio.gather(*(route_type(item) for item in type_items))
    await llm.close()
    save(results_dir / "routing.json", {
        "model": model_name(get_settings()),
        "calls": totals["calls"],
        "tokens": totals["tokens"],
        "rows": rows,
        "type_rows": type_rows,
    })


# ── Réponses : multi-agents contre un seul prompt ─────────────────────────


async def answer_multi(request: str) -> tuple[str, dict]:
    response = await Orchestrator().process(request)
    meta = response.metadata
    return response.content, {"agents": [meta["primary_agent"], *meta["supporting_agents"]]}


async def answer_single(request: str) -> tuple[str, dict]:
    """Même recherche et même LLM, sans filtre ni routage : un appel."""
    passages = engine.format_context(await asyncio.to_thread(engine.retrieve, request))
    result = await llm_client.get_llm_client().chat([
        {"role": "system", "content": SINGLE_PROMPT},
        {"role": "user", "content": f"Extraits de cours :\n---\n{passages}\n---\n\n{request}"},
    ])
    return result["choices"][0]["message"]["content"], {}


async def judge(llm: CountingLLM, request: str, first: str, second: str) -> dict:
    prompt = (
        f"Demande de l'étudiant :\n{request}\n\n"
        f"=== Réponse 1 ===\n{first}\n\n=== Réponse 2 ===\n{second}"
    )
    messages = [
        {"role": "system", "content": JUDGE_PROMPT},
        {"role": "user", "content": prompt},
    ]
    result = await llm.chat(messages, temperature=0.0)
    content = result["choices"][0]["message"]["content"]
    found = re.search(r"\{.*\}", content, re.DOTALL)
    try:
        verdict = json.loads(found.group(0)) if found else {}
    except json.JSONDecodeError:
        verdict = {}
    winner = str(verdict.get("winner"))
    if winner not in ("1", "2", "tie"):
        return {"winner": "tie", "reason": "jugement illisible", "unreadable": True}
    return {"winner": winner, "reason": str(verdict.get("reason", ""))}


async def run_answers(args: argparse.Namespace, results_dir: Path) -> None:
    trial = results_dir != RESULTS_DIR
    settings = get_settings()
    path = results_dir / "answers.json"
    judge_settings = settings.model_copy(update={
        "llm_model": args.judge
        or (VERTEX_JUDGE if resolve_provider(settings) == "vertex" else settings.llm_model),
        "llm_reasoning_effort": "low",  # ce modèle refuse « minimal »
    })
    data = {"model": model_name(settings), "judge": model_name(judge_settings), "rows": []}
    if path.exists():
        previous = json.loads(path.read_text(encoding="utf-8"))
        if any(previous[key] != data[key] for key in ("model", "judge")):
            raise SystemExit(f"{path} vient d'autres modèles : supprimez-le pour recommencer.")
        data = previous
    done = {row["id"] for row in data["rows"]}

    index_corpus(args.corpus)
    engine.retrieve("Chargement des modèles, hors mesure de latence")
    llm = CountingLLM(LLMClient(settings))
    judge_llm = CountingLLM(LLMClient(judge_settings))
    llm_client._llm_client = llm

    # Une requête à la fois, pour que la latence veuille dire quelque chose ; un essai
    # ne la publie pas et peut tout lancer en parallèle.
    answer_slots = asyncio.Semaphore(PARALLEL_CALLS if trial else 1)

    async def respond(position: int, item: dict) -> None:
        row: dict[str, Any] = {"id": item["id"], "agent": item["agent"]}
        systems = [("multi", answer_multi), ("single", answer_single)]
        async with answer_slots:
            # Une fois sur deux, le prompt unique passe en premier
            for name, answer in systems if position % 2 == 0 else reversed(systems):
                counter: Counter[str] = Counter()
                usage.set(counter)
                start = time.perf_counter()
                text, extra = await answer(item["request"])
                row[name] = {
                    "answer": text,
                    "seconds": round(time.perf_counter() - start, 2),
                    "calls": counter["calls"],
                    "tokens": counter["tokens"],
                    **extra,
                }
        data["rows"].append(row)
        save(path, data)  # une interruption ne perd que la requête en cours
        print(f"{item['id']}: répondu", flush=True)

    todo = [i for i in load_requests(args.limit) if i["id"] not in done]
    await asyncio.gather(*(respond(n, item) for n, item in enumerate(todo)))

    # Le jugement vient après : en parallèle, il ne fausse pas la latence des réponses
    requests = {item["id"]: item["request"] for item in load_requests(None)}
    slots = asyncio.Semaphore(PARALLEL_CALLS)

    async def compare(row: dict) -> None:
        request = requests[row["id"]]
        multi, single = row["multi"]["answer"], row["single"]["answer"]
        async with slots:
            first = await judge(judge_llm, request, multi, single)
            swapped = await judge(judge_llm, request, single, multi)
        row["judgements"] = [first, swapped]
        row["winner"] = combine_verdicts(first["winner"], swapped["winner"])
        save(path, data)

    await asyncio.gather(*(compare(row) for row in data["rows"] if "winner" not in row))
    await llm.close()
    await judge_llm.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("step", choices=["routing", "retrieval", "answers"])
    parser.add_argument("--corpus", type=Path, help="dossier evaluation de RAG-Master1")
    parser.add_argument("--limit", type=int, help="essai : N requêtes par agent, ou N questions")
    parser.add_argument("--judge", help=f"modèle du juge (Vertex : {VERTEX_JUDGE})")
    parser.add_argument("--lexical", action="store_true", help="essai sans torch ni modèles BGE")
    parser.add_argument("--models-url", help="modèles BGE servis par evaluation.serve_models")
    args = parser.parse_args()
    if args.step != "routing" and not args.corpus:
        parser.error("--corpus est nécessaire pour cette étape")

    structlog.configure(wrapper_class=structlog.make_filtering_bound_logger(30))
    # Un essai ne doit jamais remplacer les résultats publiés
    trial = args.lexical or args.limit is not None
    results_dir = HERE / "trial" if trial else RESULTS_DIR
    if args.lexical:
        use_lexical_models()
    elif args.models_url:
        use_remote_models(args.models_url)

    if args.step == "retrieval":
        run_retrieval(args, results_dir)
    else:
        asyncio.run({"routing": run_routing, "answers": run_answers}[args.step](args, results_dir))
    print(f"Résultats : {results_dir / (args.step + '.json')}")


if __name__ == "__main__":
    main()
