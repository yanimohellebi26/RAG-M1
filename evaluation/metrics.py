"""Mesures de l'évaluation : fonctions pures, sans modèle ni réseau."""

from __future__ import annotations

import math
import random
import re
from collections import Counter
from difflib import SequenceMatcher

AGENTS = ["rag", "notes", "exercises", "memory", "web", "research"]

# Règle de référence : les mots que le prompt de routage associe à chaque agent, et rien
# de plus. Premier motif trouvé, sinon « rag ».
KEYWORD_RULES = [
    ("memory", r"flashcards?|quiz|anki|révis(?:e|er|ions)|répétition espacée"),
    ("exercises", r"exercices?|entraîne|corrige|leetcode"),
    ("notes", r"fiches?|résumé?|carte mentale|mind ?map|notion"),
    ("research", r"papers?|articles?|documentation|état de l'art|veille"),
    ("web", r"angular|typescript|web|débog\w*|debug\w*"),
]


def keyword_agent(request: str) -> str:
    """Agent choisi par mots-clés, sans LLM."""
    text = request.lower()
    for agent, pattern in KEYWORD_RULES:
        if re.search(rf"\b(?:{pattern})\b", text):
            return agent
    return "rag"


def wilson_interval(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """Intervalle de confiance à 95 % d'une proportion."""
    if total == 0:
        return 0.0, 1.0
    p = successes / total
    center = (p + z * z / (2 * total)) / (1 + z * z / total)
    margin = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total**2)) / (1 + z * z / total)
    return center - margin, center + margin


def bootstrap_interval(values: list[float], rounds: int = 5000) -> tuple[float, float]:
    """Intervalle à 95 % d'une moyenne, par rééchantillonnage (graine fixe)."""
    rng = random.Random(0)
    means = sorted(sum(rng.choices(values, k=len(values))) / len(values) for _ in range(rounds))
    return means[int(rounds * 0.025)], means[int(rounds * 0.975)]


def confusion_matrix(expected: list[str], predicted: list[str]) -> list[list[int]]:
    """Lignes : agent attendu ; colonnes : agent choisi."""
    counts = Counter(zip(expected, predicted, strict=True))
    return [[counts[(e, p)] for p in AGENTS] for e in AGENTS]


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def covers_passage(chunk: str, passage: str, share: float = 0.5) -> bool:
    """Vrai si `chunk` contient d'un seul tenant au moins `share` du passage annoté.

    Les passages annotés (350 caractères au plus) dépassent le recouvrement de 64
    caractères : l'un d'eux peut être à cheval sur deux extraits.
    """
    chunk, passage = normalize(chunk), normalize(passage)
    match = SequenceMatcher(None, chunk, passage, autojunk=False).find_longest_match()
    return match.size >= share * len(passage)


def combine_verdicts(first: str, swapped: str) -> str:
    """Verdict final de deux jugements, le second avec les réponses échangées.

    Chaque jugement vaut "1", "2" ou "tie". Au premier passage, la réponse 1 est celle
    du multi-agents. Un système ne gagne que si les deux jugements le désignent.
    """
    if first == "1" and swapped == "2":
        return "multi"
    if first == "2" and swapped == "1":
        return "single"
    return "tie"
