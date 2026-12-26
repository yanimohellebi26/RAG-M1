"""Écrit les tableaux du README à partir des fichiers de evaluation/results/.

    python -m evaluation.report            # met à jour le README
    python -m evaluation.report --check    # échoue si le README n'est pas à jour (CI)

Aucun appel réseau : les tableaux se régénèrent depuis les résultats versionnés. Une
étape sans fichier de résultats est annoncée comme non mesurée.
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter
from pathlib import Path

from evaluation.metrics import (
    AGENTS,
    bootstrap_interval,
    confusion_matrix,
    wilson_interval,
)

HERE = Path(__file__).resolve().parent
README = HERE.parent / "README.md"
START, END = "<!-- EVALUATION:DEBUT -->", "<!-- EVALUATION:FIN -->"
NOT_MEASURED = "_Pas encore mesuré : cette étape demande bge-m3 et le re-ranker (GPU conseillé)._"


def percent(value: float) -> str:
    return f"{100 * value:.0f} %"


def interval(bounds: tuple[float, float]) -> str:
    return f"[{100 * bounds[0]:.0f} ; {100 * bounds[1]:.0f}]"


def proportion(successes: int, total: int) -> str:
    share = percent(successes / total) if total else "—"
    return f"{share} ({successes}/{total}) | {interval(wilson_interval(successes, total))}"


def routing_section(data: dict) -> str:
    rows = data["rows"]
    total = len(rows)
    expected = [r["expected"] for r in rows]
    majority = max(Counter(expected).values())

    lines = [
        f"Modèle : `{data['model']}`, température 0. {total} requêtes étiquetées, "
        f"{total // len(AGENTS)} par agent ({data['calls']} appels, {data['tokens']} tokens ; "
        f"{statistics.median(r['seconds'] for r in rows):.1f} s par décision en médiane).",
        "",
        "| Routeur | Bon agent principal | IC à 95 % |",
        "|---|---|---|",
    ]
    for name, key in [("LLM (RAG-M1)", "llm"), ("Règle par mots-clés", "keywords")]:
        lines.append(f"| {name} | {proportion(sum(r[key] == r['expected'] for r in rows), total)} |")
    lines.append(f"| Toujours le même agent | {proportion(majority, total)} |")

    lines += ["", "| Formulation | LLM | Mots-clés |", "|---|---|---|"]
    labels = {"direct": "directe (« fais une fiche »)", "indirect": "indirecte (« une page à relire »)"}
    for wording, label in labels.items():
        group = [r for r in rows if r["wording"] == wording]
        cells = [f"{sum(r[k] == r['expected'] for r in group)}/{len(group)}" for k in ("llm", "keywords")]
        lines.append(f"| {label} | {' | '.join(cells)} |")

    course_ok = sum(r["llm_course"] == r["expected_course"] for r in rows)
    course_wrong = sum(r["llm_course"] not in (None, r["expected_course"]) for r in rows)
    lines += [
        "",
        f"Filtre matière : {course_ok}/{total} corrects, {course_wrong} vers une autre matière, "
        f"{total - course_ok - course_wrong} sans filtre.",
        "",
        *doc_type_lines(rows, data.get("type_rows", [])),
        "Matrice de confusion du LLM (lignes : agent attendu ; colonnes : agent choisi) :",
        "",
        "| | " + " | ".join(AGENTS) + " |",
        "|---|" + "---|" * len(AGENTS),
    ]
    for agent, counts in zip(AGENTS, confusion_matrix(expected, [r["llm"] for r in rows]), strict=True):
        lines.append(f"| **{agent}** | " + " | ".join(str(c) if c else "·" for c in counts) + " |")
    return "\n".join(lines)


def doc_type_lines(rows: list[dict], type_rows: list[dict]) -> list[str]:
    if not all("applied_doc_type" in r for r in rows):
        return []
    guessed = sum(r["llm_doc_type"] is not None for r in rows)
    applied = sum(r["applied_doc_type"] is not None for r in rows)
    lines = [
        f"Filtre de type : proposé par le LLM pour {guessed} requêtes sur {len(rows)}, appliqué "
        f"à la recherche pour {applied} (il faut que la question demande ces documents).",
        "",
    ]
    if type_rows:
        lines += [
            f"{len(type_rows)} autres demandes, écrites pour ce filtre :",
            "",
            "| Demande | Type proposé par le LLM | Type appliqué |",
            "|---|---|---|",
        ]
        asked = [r for r in type_rows if r["expected_doc_type"]]
        others = [r for r in type_rows if not r["expected_doc_type"]]
        for label, group in [
            ("vise un type de document (« le corrigé du TD ») : bon type", asked),
            ("n'en vise pas (« réviser mon partiel ») : filtre à tort", others),
        ]:
            cells = [
                sum(r[key] is not None and r[key] == (r["expected_doc_type"] or r[key]) for r in group)
                for key in ("llm_doc_type", "applied_doc_type")
            ]
            lines.append(f"| {label} | " + " | ".join(f"{c}/{len(group)}" for c in cells) + " |")
        lines.append("")
    return lines


def retrieval_section(data: dict) -> str:
    rows = data["rows"]
    total = len(rows)

    def recall(key: str) -> str:
        return proportion(sum(r[key] is not None and r[key] <= 5 for r in rows), total)

    return "\n".join([
        f"{total} questions annotées de RAG-Master1, {data['corpus']['documents']} articles, "
        f"{data['corpus']['chunks']} passages de {data['chunk_size']} caractères au plus ; "
        f"{data['reachable']}/{total} réponses retrouvables (un extrait contient "
        "au moins la moitié du passage annoté).",
        "",
        "| Rappel@5 | Bon passage | IC à 95 % | Bon document | IC à 95 % |",
        "|---|---|---|---|---|",
        f"| `{data['embedding']}` seul | {recall('vector_rank')} | {recall('vector_document_rank')} |",
        f"| puis `{data['reranker']}` | {recall('reranked_rank')} "
        f"| {recall('reranked_document_rank')} |",
    ])


def answers_section(data: dict) -> str:
    rows = [r for r in data["rows"] if "winner" in r]
    total = len(rows)
    wins = Counter(r["winner"] for r in rows)
    score = {"multi": 1.0, "single": -1.0, "tie": 0.0}
    values = [score[r["winner"]] for r in rows]
    low, high = bootstrap_interval(values)
    unreadable = sum(j.get("unreadable", False) for r in rows for j in r["judgements"])

    lines = [
        f"Réponses : `{data['model']}` ; juge : `{data['judge']}`. {total} requêtes, jugées deux "
        "fois à l'aveugle avec les réponses échangées ; un système ne gagne que si les deux "
        f"jugements le désignent. {unreadable} jugement(s) illisible(s), comptés comme égalité.",
        "",
        "| Multi-agents préféré | Prompt unique préféré | Égalité | Écart (IC à 95 %) |",
        "|---|---|---|---|",
        f"| {wins['multi']} | {wins['single']} | {wins['tie']} "
        f"| {100 * statistics.mean(values):+.0f} points [{100 * low:+.0f} ; {100 * high:+.0f}] |",
        "",
        "| Système | Appels LLM (moyenne) | Tokens (moyenne) | Latence médiane |",
        "|---|---|---|---|",
    ]
    for name, key in [("Multi-agents", "multi"), ("Prompt unique", "single")]:
        lines.append(
            f"| {name} | {statistics.mean(r[key]['calls'] for r in rows):.1f} "
            f"| {statistics.mean(r[key]['tokens'] for r in rows):.0f} "
            f"| {statistics.median(r[key]['seconds'] for r in rows):.1f} s |"
        )

    first = Counter(r["first_judging"]["winner"] for r in rows if "first_judging" in r)
    if first:
        lines += [
            "",
            "Un premier jugement donnait "
            f"{first['multi']} / {first['single']} / {first['tie']}. Il est écarté : sa consigne ne "
            "disait pas que les réponses citent des extraits de cours, et le juge prenait souvent "
            "ces citations pour des inventions. Les mêmes réponses ont été rejugées avec une "
            "consigne qui le précise ; les deux séries sont dans `evaluation/results/answers.json`.",
        ]

    lines += ["", "| Agent attendu | Multi-agents | Prompt unique | Égalité |", "|---|---|---|---|"]
    for agent in AGENTS:
        group = Counter(r["winner"] for r in rows if r["agent"] == agent)
        lines.append(f"| {agent} | {group['multi']} | {group['single']} | {group['tie']} |")
    if "reference_check" in data:
        lines += ["", *references_table(data)]
    return "\n".join(lines)


def references_table(data: dict) -> list[str]:
    """Références fausses relevées à la main dans les réponses aux demandes « research »."""
    checks = [r["reference_check"] for r in data["rows"] if "reference_check" in r]
    lines = [
        f"Références citées dans les {len(checks)} réponses « research », contrôlées le "
        f"{data['reference_check']['date']} avec arXiv, Crossref et les adresses données :",
        "",
        "| Système | Réponses touchées | Article introuvable | Référence erronée | Lien mort |",
        "|---|---|---|---|---|",
    ]
    for name, key in [("Multi-agents", "multi"), ("Prompt unique", "single")]:
        found = Counter(problem["status"] for check in checks for problem in check[key])
        lines.append(
            f"| {name} | {sum(bool(check[key]) for check in checks)}/{len(checks)} "
            f"| {found['introuvable']} | {found['erronée']} | {found['lien mort']} |"
        )
    return lines


SECTIONS = [
    ("Routage", "routing", routing_section),
    ("Recherche, avec et sans re-ranking", "retrieval", retrieval_section),
    ("Multi-agents contre un seul prompt RAG", "answers", answers_section),
]


def build(results_dir: Path) -> str:
    parts = []
    for title, name, section in SECTIONS:
        path = results_dir / f"{name}.json"
        body = section(json.loads(path.read_text(encoding="utf-8"))) if path.exists() else NOT_MEASURED
        parts.append(f"#### {title}\n\n{body}")
    return "\n\n".join(parts)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="ne rien écrire, vérifier")
    parser.add_argument("--trial", action="store_true", help="afficher les résultats d'un essai")
    args = parser.parse_args()

    if args.trial:
        print(build(HERE / "trial"))
        return

    readme = README.read_text(encoding="utf-8")
    before, rest = readme.split(START)
    _, after = rest.split(END)
    updated = f"{before}{START}\n\n{build(HERE / 'results')}\n\n{END}{after}"
    if args.check:
        if updated != readme:
            raise SystemExit("README périmé : lancer python -m evaluation.report")
        print("README à jour")
        return
    README.write_text(updated, encoding="utf-8")


if __name__ == "__main__":
    main()
