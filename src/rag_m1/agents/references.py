"""Retrait des liens et identifiants d'articles que rien ne permet de vérifier.

Aucun agent n'a accès au web : une adresse, un DOI ou un numéro arXiv qui ne vient ni de la
question ni des extraits de cours est donc écrit de mémoire par le LLM, et souvent faux.
"""

from __future__ import annotations

import re

REMOVED = "[référence non vérifiée, retirée]"

# Les DOI et certaines adresses contiennent des parenthèses : 10.1016/0004-3702(75)90019-3
_PATH = r"(?:[^\s<>\"'`\[\]()]|\([^\s()]*\))+"
_REFERENCE = (
    rf"https?://{_PATH}"
    rf"|(?:dx\.)?doi\.org/{_PATH}"
    rf"|arxiv\.org/{_PATH}"
    r"|arxiv\s*:\s*(?:[a-z-]+(?:\.[a-z]{2})?/\d{7}|\d{4}\.\d{4,5})(?:v\d+)?"
    rf"|(?:doi\s*:\s*)?\b10\.\d{{4,9}}/{_PATH}"
)
REFERENCE = re.compile(_REFERENCE, re.IGNORECASE)
MARKDOWN_LINK = re.compile(rf"\[([^\[\]]*)\]\(\s*<?({_REFERENCE})>?[^()]*\)", re.IGNORECASE)
LOCAL = re.compile(r"https?://(?:localhost|127\.0\.0\.1)\b", re.IGNORECASE)


def remove_unverified_references(answer: str, known: str) -> str:
    """Retire de `answer` les références absentes de `known` (question et extraits de cours)."""
    known = known.lower()
    removed = 0

    def unverified(reference: str) -> bool:
        reference = reference.rstrip(".,;:!?*_").lower()
        return not LOCAL.match(reference) and reference not in known

    def clean_link(match: re.Match[str]) -> str:
        nonlocal removed
        label, target = match.group(1), match.group(2)
        if not unverified(target):
            return match.group(0)
        removed += 1
        return REMOVED if REFERENCE.search(label) or not label.strip() else f"{label} {REMOVED}"

    def clean_reference(match: re.Match[str]) -> str:
        nonlocal removed
        reference = match.group(0)
        if not unverified(reference):
            return reference
        removed += 1
        return REMOVED + reference[len(reference.rstrip(".,;:!?*_")) :]

    answer = REFERENCE.sub(clean_reference, MARKDOWN_LINK.sub(clean_link, answer))
    if removed:
        answer += (
            "\n\n> Des liens ou identifiants d'articles ont été retirés de cette réponse : "
            "l'assistant n'a pas d'accès au web et ne peut pas les vérifier."
        )
    return answer
