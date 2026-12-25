"""Chargement de documents multi-formats (PDF, TXT, CSV, ZIP)."""

from __future__ import annotations

import csv
import re
import tempfile
import zipfile
from pathlib import Path
from typing import TYPE_CHECKING

import fitz  # PyMuPDF
import structlog

from rag_m1.courses import COURSES, CourseInfo

if TYPE_CHECKING:
    pass

logger = structlog.get_logger(__name__)

# Extensions supportées dans les ZIP
SUPPORTED_IN_ZIP = {".pdf", ".txt", ".csv", ".py", ".java", ".js", ".ts", ".r", ".json", ".xml", ".owl", ".md"}


def extract_text_from_pdf(path: Path) -> str:
    """Extrait le texte d'un PDF avec PyMuPDF."""
    try:
        doc = fitz.open(str(path))
        pages: list[str] = []
        for page_num, page in enumerate(doc, 1):
            text = page.get_text("text")
            if text.strip():
                pages.append(f"[Page {page_num}]\n{text}")
        doc.close()
        return "\n\n".join(pages)
    except Exception:
        logger.warning("pdf_extraction_failed", path=str(path))
        return ""


def extract_text_from_txt(path: Path) -> str:
    """Lit un fichier texte."""
    encodings = ["utf-8", "latin-1", "cp1252"]
    for enc in encodings:
        try:
            return path.read_text(encoding=enc)
        except (UnicodeDecodeError, ValueError):
            continue
    return ""


def extract_text_from_csv(path: Path, max_rows: int = 500) -> str:
    """Extrait les premières lignes d'un CSV sous forme textuelle."""
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            reader = csv.reader(f)
            lines: list[str] = []
            for i, row in enumerate(reader):
                if i >= max_rows:
                    lines.append(f"... ({max_rows}+ lignes tronquées)")
                    break
                lines.append(" | ".join(row))
            return "\n".join(lines)
    except Exception:
        logger.warning("csv_extraction_failed", path=str(path))
        return ""


def extract_from_zip(path: Path) -> list[tuple[str, str]]:
    """Extrait les fichiers textuels depuis une archive ZIP.

    Returns:
        Liste de tuples (nom_fichier, contenu_texte).
    """
    results: list[tuple[str, str]] = []
    try:
        with zipfile.ZipFile(path, "r") as zf:
            for info in zf.infolist():
                if info.is_dir():
                    continue
                ext = Path(info.filename).suffix.lower()
                if ext not in SUPPORTED_IN_ZIP:
                    continue

                try:
                    data = zf.read(info.filename)
                except Exception:
                    continue

                if ext == ".pdf":
                    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
                        tmp.write(data)
                        tmp.flush()
                        text = extract_text_from_pdf(Path(tmp.name))
                else:
                    # Fichiers texte
                    for enc in ["utf-8", "latin-1", "cp1252"]:
                        try:
                            text = data.decode(enc)
                            break
                        except (UnicodeDecodeError, ValueError):
                            text = ""

                if text.strip():
                    results.append((info.filename, text))
    except Exception:
        logger.warning("zip_extraction_failed", path=str(path))
    return results


class DocumentRecord:
    """Représente un document chargé avec ses métadonnées."""

    def __init__(
        self,
        text: str,
        source_path: str,
        course: CourseInfo,
        doc_type: str = "unknown",
        title: str = "",
    ) -> None:
        self.text = text
        self.source_path = source_path
        self.course = course
        self.doc_type = doc_type  # cm, td, tp, exam, correction, other
        self.title = title or Path(source_path).stem

    @property
    def metadata(self) -> dict:
        """Métadonnées pour le vector store."""
        return {
            "source": self.source_path,
            "course_code": self.course.code,
            "course_name": self.course.name_fr,
            "course_dir": self.course.directory,
            "doc_type": self.doc_type,
            "title": self.title,
        }


# Le premier motif trouvé l'emporte. Un mot s'arrête aux chiffres et aux « _ » : « CM1 » est un
# cours, mais « moustaches » (ch), « correlation » (cor) et « resolution » ne disent rien du type.
DOC_TYPE_PATTERNS = [
    (doc_type, re.compile(rf"(?<![^\W\d_])(?:{words})(?![^\W\d_])"))
    for doc_type, words in [
        ("correction", r"\w*(?:corrig|correction)\w*|solutions?|cor"),
        ("exam", r"exams?|examens?|annales?|ct|cc"),
        ("cm", r"cms?|cours|ch|chap|chapitres?|lectures?"),
        ("td", r"tds?"),
        ("tp", r"tps?"),
        ("project", r"projets?|sujets?"),
    ]
]


def classify_document(filename: str) -> str:
    """Classifie un document selon son nom de fichier."""
    # « CoursAlgo » et « TDAngular » comptent deux mots
    name = re.sub(r"(?<=[a-zé])(?=[A-Z])|(?<=[A-Z]{2})(?=[A-Z][a-z]{2})", "_", filename).lower()
    for doc_type, pattern in DOC_TYPE_PATTERNS:
        if pattern.search(name):
            return doc_type
    return "other"


def load_course_directory(course_dir: Path, course: CourseInfo) -> list[DocumentRecord]:
    """Charge tous les documents d'un répertoire de cours."""
    records: list[DocumentRecord] = []

    if not course_dir.exists():
        logger.warning("course_dir_not_found", path=str(course_dir))
        return records

    for file_path in sorted(course_dir.iterdir()):
        if file_path.is_dir():
            continue

        ext = file_path.suffix.lower()
        doc_type = classify_document(file_path.name)
        # Relatif au dossier des cours : un fichier garde la même source (donc les mêmes
        # points Qdrant) quel que soit l'endroit d'où il est indexé, hôte ou conteneur.
        source = file_path.relative_to(course_dir.parent).as_posix()

        if ext == ".pdf":
            text = extract_text_from_pdf(file_path)
            if text.strip():
                records.append(
                    DocumentRecord(
                        text=text,
                        source_path=source,
                        course=course,
                        doc_type=doc_type,
                        title=file_path.stem,
                    )
                )

        elif ext == ".txt":
            text = extract_text_from_txt(file_path)
            if text.strip():
                records.append(
                    DocumentRecord(
                        text=text,
                        source_path=source,
                        course=course,
                        doc_type=doc_type,
                        title=file_path.stem,
                    )
                )

        elif ext == ".csv":
            text = extract_text_from_csv(file_path)
            if text.strip():
                records.append(
                    DocumentRecord(
                        text=text,
                        source_path=source,
                        course=course,
                        doc_type=doc_type,
                        title=file_path.stem,
                    )
                )

        elif ext == ".zip":
            zip_contents = extract_from_zip(file_path)
            for inner_name, text in zip_contents:
                inner_type = classify_document(inner_name)
                records.append(
                    DocumentRecord(
                        text=text,
                        source_path=f"{source}::{inner_name}",
                        course=course,
                        doc_type=inner_type,
                        title=Path(inner_name).stem,
                    )
                )

    logger.info(
        "course_loaded",
        course=course.code,
        directory=course.directory,
        documents=len(records),
    )
    return records


def load_all_courses(courses_root: Path) -> list[DocumentRecord]:
    """Charge tous les cours depuis le répertoire racine."""
    all_records: list[DocumentRecord] = []

    for dir_name, course in COURSES.items():
        course_dir = courses_root / dir_name
        records = load_course_directory(course_dir, course)
        all_records.extend(records)

    logger.info("all_courses_loaded", total_documents=len(all_records))
    return all_records
