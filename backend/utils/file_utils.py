"""
file_utils.py — Filesystem helpers used across the RAG pipeline.

Three responsibilities:
    1. Detect whether an uploaded file is a PDF or Excel spreadsheet.
    2. Ensure all required data directories exist before the app needs them.
    3. Sanitise raw extracted text before it enters the embedding pipeline.
"""

import re
import unicodedata
from pathlib import Path

from config.settings import settings
from utils.logger import get_logger

logger = get_logger(__name__)


# ── File Type Detection ───────────────────────────────────────────────────────

# Magic-byte signatures (first bytes of the file)
_PDF_MAGIC = b"%PDF"
_XLSX_MAGIC = b"PK\x03\x04"   # XLSX is a ZIP archive; ZIP magic bytes

# Extension fallback map
_EXT_MAP: dict[str, str] = {
    ".pdf": "pdf",
    ".xlsx": "excel",
    ".xls": "excel",
    ".xlsm": "excel",
}


def detect_file_type(path: Path | str) -> str:
    """
    Determine whether a file is a PDF or an Excel spreadsheet.

    Strategy:
        1. Read the first 8 bytes and compare against known magic numbers.
           Magic-byte detection is more reliable than extension-sniffing because
           users sometimes rename files or upload without an extension.
        2. Fall back to extension mapping if bytes are inconclusive.

    Args:
        path (Path | str): Absolute or relative path to the file.

    Returns:
        str: "pdf" or "excel".

    Raises:
        ValueError: If the file type cannot be determined.
        FileNotFoundError: If the file does not exist.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    # Magic-byte check
    with open(path, "rb") as fh:
        header = fh.read(8)

    if header.startswith(_PDF_MAGIC):
        logger.debug("detect_file_type: '%s' identified as PDF via magic bytes", path.name)
        return "pdf"

    if header.startswith(_XLSX_MAGIC):
        logger.debug("detect_file_type: '%s' identified as Excel via magic bytes", path.name)
        return "excel"

    # Extension fallback
    ext = path.suffix.lower()
    if ext in _EXT_MAP:
        file_type = _EXT_MAP[ext]
        logger.debug(
            "detect_file_type: '%s' identified as %s via extension fallback",
            path.name,
            file_type,
        )
        return file_type

    raise ValueError(
        f"Unsupported file type for '{path.name}'. "
        f"Expected PDF (.pdf) or Excel (.xlsx/.xls/.xlsm). "
        f"Magic bytes: {header!r}"
    )


# ── Directory Bootstrap ───────────────────────────────────────────────────────

_REQUIRED_DIRS: list[Path] = [
    settings.UPLOAD_DIR,
    settings.BM25_INDEX_DIR,
    settings.LOG_DIR,
    settings.IMAGE_DIR,
]


def ensure_dirs() -> None:
    """
    Create all required application directories if they do not already exist.

    Called once at FastAPI startup (lifespan event) so that later code can
    assume all paths exist without adding defensive mkdir() calls everywhere.

    Directories created:
        - data/uploads/      — temporary storage for uploaded files
        - data/bm25_index/   — serialised BM25 pickle files
        - logs/              — rotating log files

    Returns:
        None
    """
    for directory in _REQUIRED_DIRS:
        directory.mkdir(parents=True, exist_ok=True)
        logger.debug("ensure_dirs: directory ready — %s", directory)
    logger.info("ensure_dirs: all required directories verified.")


# ── Text Cleaning ─────────────────────────────────────────────────────────────

# Pre-compiled patterns for performance (called thousands of times per ingest)
_NULL_BYTE_RE = re.compile(r"\x00")
_MULTI_SPACE_RE = re.compile(r"[ \t]+")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
_CONTROL_CHAR_RE = re.compile(r"[\x01-\x08\x0b\x0c\x0e-\x1f\x7f]")


def clean_text(text: str) -> str:
    """
    Sanitise raw text extracted from PDFs or spreadsheets.

    Why this matters:
        Raw extraction often contains null bytes (from binary PDF streams),
        multiple consecutive spaces/newlines (from column layouts), and
        Unicode control characters that confuse tokenisers.  Cleaning here
        means all downstream components (chunker, embedder, BM25) receive
        consistent, well-formed text.

    Operations applied in order:
        1. NFC Unicode normalisation — unifies characters with multiple
           representations (e.g. accented letters composed differently).
        2. Remove null bytes — common PDF extraction artefact.
        3. Remove ASCII control characters (except \\t, \\n, \\r).
        4. Collapse runs of spaces/tabs to a single space.
        5. Collapse 3+ consecutive newlines to 2 (preserve paragraph breaks).
        6. Strip leading/trailing whitespace.

    Args:
        text (str): Raw extracted text, possibly dirty.

    Returns:
        str: Cleaned, normalised text ready for chunking and embedding.
    """
    if not text:
        return ""

    # 1. Unicode normalisation
    text = unicodedata.normalize("NFC", text)

    # 2. Null bytes
    text = _NULL_BYTE_RE.sub("", text)

    # 3. Control characters (keep \t=0x09, \n=0x0A, \r=0x0D)
    text = _CONTROL_CHAR_RE.sub("", text)

    # 4. Collapse horizontal whitespace
    text = _MULTI_SPACE_RE.sub(" ", text)

    # 5. Collapse excessive newlines
    text = _MULTI_NEWLINE_RE.sub("\n\n", text)

    # 6. Strip edges
    return text.strip()
