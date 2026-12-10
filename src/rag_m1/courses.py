"""Métadonnées des matières M1 Informatique."""

from __future__ import annotations

import re
from dataclasses import dataclass, field


@dataclass(frozen=True)
class CourseInfo:
    """Informations sur une matière."""

    code: str
    name: str
    name_fr: str
    directory: str
    keywords: list[str] = field(default_factory=list)
    description: str = ""


# Mapping répertoire -> métadonnées de la matière
COURSES: dict[str, CourseInfo] = {
    "Algo": CourseInfo(
        code="ALGO",
        name="Algorithms & Functional Programming",
        name_fr="Algorithmique & Programmation Fonctionnelle",
        directory="Algo",
        keywords=[
            "algorithme",
            "complexité",
            "graphe",
            "dijkstra",
            "programmation dynamique",
            "programmation fonctionnelle",
            "récursion",
            "programmation linéaire",
            "arbre",
            "tri",
        ],
        description="Algorithmique avancée: programmation fonctionnelle, récursion terminale, graphes, programmation dynamique et linéaire.",
    ),
    "AnalyseExplo": CourseInfo(
        code="AVD",
        name="Exploratory Data Analysis & Visualization",
        name_fr="Analyse et Visualisation de Données",
        directory="AnalyseExplo",
        keywords=[
            "statistiques",
            "R",
            "visualisation",
            "ACP",
            "analyse en composantes principales",
            "clustering",
            "iris",
            "données",
            "boxplot",
            "histogramme",
        ],
        description="Analyse exploratoire de données avec R: statistiques descriptives, ACP, visualisations, clustering.",
    ),
    "Cloud": CourseInfo(
        code="CLOUD",
        name="Networking & Cloud Computing",
        name_fr="Réseaux & Cloud",
        directory="Cloud",
        keywords=[
            "réseau",
            "TCP",
            "IP",
            "HTTP",
            "cloud",
            "couche",
            "protocole",
            "routage",
            "DNS",
            "socket",
        ],
        description="Réseaux informatiques et cloud computing: couches OSI, protocoles, routage, services cloud.",
    ),
    "CWA": CourseInfo(
        code="CWA",
        name="Advanced Web Design",
        name_fr="Conception Web Avancée",
        directory="CWA",
        keywords=[
            "Angular",
            "TypeScript",
            "SEO",
            "référencement",
            "web",
            "composant",
            "routage",
            "test",
            "frontend",
            "SPA",
        ],
        description="Conception web avancée: Angular, TypeScript, routage SPA, tests, référencement.",
    ),
    "GenieLog": CourseInfo(
        code="GL",
        name="Software Engineering",
        name_fr="Génie Logiciel",
        directory="GenieLog",
        keywords=[
            "BPMN",
            "UML",
            "processus",
            "modélisation",
            "cycle de vie",
            "agile",
            "scrum",
            "génie logiciel",
        ],
        description="Génie logiciel: modélisation BPMN, processus métier, cycle de vie logiciel.",
    ),
    "IA": CourseInfo(
        code="IA",
        name="Artificial Intelligence — Supervised Learning",
        name_fr="Intelligence Artificielle — Apprentissage Supervisé",
        directory="IA",
        keywords=[
            "machine learning",
            "apprentissage supervisé",
            "classification",
            "régression",
            "SVM",
            "arbre de décision",
            "random forest",
            "neural network",
            "deep learning",
        ],
        description="IA et machine learning: apprentissage supervisé, classification, régression, réseaux de neurones.",
    ),
    "Logique": CourseInfo(
        code="LOG",
        name="Logic, Prolog & Description Logics",
        name_fr="Logique, Prolog & Logiques de Description",
        directory="Logique",
        keywords=[
            "logique",
            "Prolog",
            "OWL",
            "ontologie",
            "SWRL",
            "description logics",
            "raisonnement",
            "prédicat",
            "résolution",
            "unification",
        ],
        description="Logique formelle, programmation Prolog, logiques de description (OWL/SWRL), raisonnement automatique.",
    ),
    "SGBDGraphes": CourseInfo(
        code="SGBDG",
        name="Graph Databases",
        name_fr="SGBD Graphes",
        directory="SGBDGraphes",
        keywords=[
            "neo4j",
            "cypher",
            "graphe",
            "noeud",
            "relation",
            "base de données graphe",
        ],
        description="Bases de données orientées graphes: Neo4j, Cypher, modélisation graphe.",
    ),
    "SGD": CourseInfo(
        code="SGD",
        name="Data Management Systems (MongoDB)",
        name_fr="Systèmes de Gestion de Données",
        directory="SGD",
        keywords=[
            "MongoDB",
            "NoSQL",
            "document",
            "JSON",
            "agrégation",
            "pipeline",
            "collection",
            "index",
            "schéma",
        ],
        description="Gestion de données NoSQL avec MongoDB: modèle document, requêtes, agrégation, indexation.",
    ),
    "SystDistri": CourseInfo(
        code="SD",
        name="Distributed Systems",
        name_fr="Systèmes Distribués",
        directory="SystDistri",
        keywords=[
            "distribué",
            "RMI",
            "MPI",
            "MapReduce",
            "Hadoop",
            "acteur",
            "JMS",
            "middleware",
            "consensus",
            "tolérance aux pannes",
        ],
        description="Systèmes distribués: algorithmes distribués, RMI, MPI, MapReduce/Hadoop, modèle acteur, JMS.",
    ),
}


def get_course_by_directory(directory: str) -> CourseInfo | None:
    """Retourne la CourseInfo pour un répertoire donné."""
    return COURSES.get(directory)


def get_all_courses() -> list[CourseInfo]:
    """Retourne toutes les matières."""
    return list(COURSES.values())


def _contains_term(term: str, text: str) -> bool:
    """Vrai si `term` apparaît dans `text` comme mot entier (pas comme sous-chaîne).

    Évite que des mots-clés courts (« R », « IP », code « IA ») correspondent
    à n'importe quel mot qui les contient (« Écris », « initial »...).
    """
    return re.search(rf"(?<!\w){re.escape(term.lower())}(?!\w)", text) is not None


def match_course_by_query(query: str) -> list[CourseInfo]:
    """Retourne les matières dont les mots-clés correspondent à la requête."""
    query_lower = query.lower()
    matches = []
    for course in COURSES.values():
        score = sum(1 for kw in course.keywords if _contains_term(kw, query_lower))
        if (
            score > 0
            or _contains_term(course.code, query_lower)
            or course.name_fr.lower() in query_lower
        ):
            matches.append((score, course))
    matches.sort(key=lambda x: x[0], reverse=True)
    return [c for _, c in matches]
