"""Évaluation de RAG-M1 : routage, recherche, et comparaison à un seul prompt RAG."""

import sys
from pathlib import Path

# Permet de lancer `python -m evaluation.run` sans installer le paquet.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
