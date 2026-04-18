"""Tests pour le module courses."""

from rag_m1.courses import COURSES, get_all_courses, get_course_by_directory, match_course_by_query


def test_courses_count():
    """Vérifie que toutes les matières sont définies."""
    assert len(COURSES) == 10


def test_get_course_by_directory():
    """Vérifie la récupération par nom de répertoire."""
    algo = get_course_by_directory("Algo")
    assert algo is not None
    assert algo.code == "ALGO"
    assert algo.name_fr == "Algorithmique & Programmation Fonctionnelle"


def test_get_course_by_directory_invalid():
    """Vérifie qu'un répertoire inexistant retourne None."""
    assert get_course_by_directory("InexistantDir") is None


def test_get_all_courses():
    """Vérifie que toutes les matières sont retournées."""
    all_courses = get_all_courses()
    assert len(all_courses) == 10
    codes = {c.code for c in all_courses}
    assert "ALGO" in codes
    assert "IA" in codes
    assert "SGD" in codes


def test_match_course_by_query_algo():
    """Vérifie la détection de la matière Algo."""
    matches = match_course_by_query("Comment fonctionne l'algorithme de Dijkstra ?")
    assert len(matches) > 0
    assert matches[0].code == "ALGO"


def test_match_course_by_query_prolog():
    """Vérifie la détection de la matière Logique."""
    matches = match_course_by_query("Écris un programme Prolog pour calculer factorielle")
    assert len(matches) > 0
    assert matches[0].code == "LOG"


def test_match_course_by_query_mongodb():
    """Vérifie la détection de la matière SGD."""
    matches = match_course_by_query("Comment faire une agrégation MongoDB ?")
    assert len(matches) > 0
    assert matches[0].code == "SGD"


def test_match_course_by_query_angular():
    """Vérifie la détection de la matière CWA."""
    matches = match_course_by_query("Créer un composant Angular avec TypeScript")
    assert len(matches) > 0
    assert matches[0].code == "CWA"


def test_match_course_by_query_by_code():
    """Vérifie la détection par code matière."""
    matches = match_course_by_query("Résume le cours de IA")
    assert any(c.code == "IA" for c in matches)
