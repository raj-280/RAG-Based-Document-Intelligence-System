"""
document_processor.py — Routes files to the correct loader and supports batch processing.

Responsibilities:
    1. Detect whether a file is a PDF or Excel spreadsheet (via extension + magic bytes).
    2. Instantiate the appropriate loader (PDFLoader / ExcelLoader).
    3. Return a flat List[Document] for a single file or a list of files.

Design:
    DocumentProcessor is stateless — it creates loader instances on demand.
    This means it's safe to share a single DocumentProcessor instance across
    threads (no mutable state).

    process_multiple() runs files sequentially. For a production system with
    many large PDFs, this could be parallelised with a ThreadPoolExecutor,
    but sequential processing is correct and predictable for 8GB RAM.
"""

from __future__ import annotations

from pathlib import Path
from typing import Union

from utils.logger import get_logger
from .pdf_loader import PDFLoader, Document
from .excel_loader import ExcelLoader

logger = get_logger(__name__)

# Extension → loader class mapping
_PDF_EXTENSIONS = {".pdf"}
_EXCEL_EXTENSIONS = {".xlsx", ".xls", ".xlsm", ".xlsb"}

# Magic byte signatures for type verification
_PDF_MAGIC = b"%PDF"
_XLSX_MAGIC = b"PK\x03\x04"   # XLSX/XLSM are ZIP archives


class DocumentProcessor:
    """
    Routes uploaded files to the correct loader (PDFLoader or ExcelLoader).

    Usage:
        processor = DocumentProcessor()
        docs = processor.process_file(Path("report.pdf"))
        all_docs = processor.process_multiple([Path("a.pdf"), Path("b.xlsx")])

    Input:  pathlib.Path or str — a single file, or a list of files.
    Output: List[Document] — flat list of all extracted Document objects.
    """

    def __init__(self) -> None:
        """
        Initialise loader instances.

        Loaders are created once at construction so their import-time costs
        (loading libraries) are paid once regardless of how many files
        are processed.
        """
        self._pdf_loader = PDFLoader()
        self._excel_loader = ExcelLoader()

    def process_file(self, path: Union[Path, str]) -> list[Document]:
        """
        Load a single file and return all its Document objects.

        Detection strategy:
            1. Try magic bytes (first 8 bytes) for reliable type detection
               regardless of filename extension.
            2. Fall back to extension mapping if magic bytes are inconclusive
               (e.g., some older .xls files don't start with ZIP magic).

        Args:
            path (Path | str): Path to a .pdf, .xlsx, .xls, or .xlsm file.

        Returns:
            List[Document]: All documents extracted from the file.
                            Empty list if the file type is unsupported or
                            if loading fails entirely.

        Raises:
            FileNotFoundError: If the file does not exist on disk.
        """
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"DocumentProcessor: file not found: {path}")

        file_type = self._detect_type(path)
        logger.info(
            "DocumentProcessor.process_file: '%s' detected as '%s'",
            path.name,
            file_type,
        )

        if file_type == "pdf":
            return self._pdf_loader.load(path)
        elif file_type == "excel":
            return self._excel_loader.load(path)
        else:
            logger.warning(
                "DocumentProcessor.process_file: unsupported type '%s' for '%s'",
                file_type,
                path.name,
            )
            return []

    def process_multiple(
        self,
        paths: list[Union[Path, str]],
    ) -> list[Document]:
        """
        Process a list of files and return all their documents as a flat list.

        Files are processed sequentially. Errors on individual files are
        logged and skipped — the remaining files are always processed.

        Args:
            paths (list[Path | str]): List of file paths to process.

        Returns:
            List[Document]: Concatenated Documents from all files, in the
                            order the files were provided.
        """
        all_docs: list[Document] = []
        total = len(paths)

        for i, path in enumerate(paths, start=1):
            path = Path(path)
            logger.info(
                "DocumentProcessor.process_multiple: file %d/%d — '%s'",
                i,
                total,
                path.name,
            )
            try:
                docs = self.process_file(path)
                all_docs.extend(docs)
                logger.debug(
                    "DocumentProcessor.process_multiple: '%s' → %d documents",
                    path.name,
                    len(docs),
                )
            except FileNotFoundError as exc:
                logger.error(
                    "DocumentProcessor.process_multiple: '%s' not found: %s",
                    path.name,
                    exc,
                )
            except Exception as exc:
                logger.error(
                    "DocumentProcessor.process_multiple: error on '%s': %s",
                    path.name,
                    exc,
                    exc_info=True,
                )

        logger.info(
            "DocumentProcessor.process_multiple: %d files → %d total documents",
            total,
            len(all_docs),
        )
        return all_docs

    def get_image_blocks(self) -> list[dict]:
        """
        Return all image blocks collected by PDFLoader during the last process_file() call.

        Pass-through to PDFLoader.get_image_blocks(). Called by RAGChain.ingest_file()
        immediately after process_file() to collect image data for chunk creation.
        Returns an empty list for Excel files since they have no embedded images.

        Returns:
            list[dict]: Image block dicts, each with keys:
                text_above, summary, ocr_text, text_below,
                image_id, image_path, page_number.
        """
        return self._pdf_loader.get_image_blocks()

    def reset_image_blocks(self) -> None:
        """
        Clear the PDFLoader's collected image blocks after they have been consumed.

        Pass-through to PDFLoader.reset_image_blocks(). Must be called by
        RAGChain.ingest_file() after get_image_blocks() so stale data from
        a previous PDF ingestion does not leak into the next file's processing.

        Returns:
            None
        """
        self._pdf_loader.reset_image_blocks()

    # ── Internal helpers ──────────────────────────────────────────────

    def _detect_type(self, path: Path) -> str:
        """
        Determine file type using magic bytes first, then extension fallback.

        Why magic bytes over extensions?
            Users sometimes rename files or upload without extensions.
            Magic bytes are written by the application that created the file
            and are far more reliable than user-supplied names.

        PDF magic:   b"%PDF" at byte offset 0.
        XLSX magic:  b"PK\\x03\\x04" (ZIP signature — XLSX is a ZIP archive).
        XLS magic:   b"\\xd0\\xcf\\x11\\xe0" (Compound Document File).

        Args:
            path (Path): File to inspect.

        Returns:
            str: "pdf", "excel", or "unknown".
        """
        try:
            with open(path, "rb") as fh:
                header = fh.read(8)
        except OSError:
            logger.warning(
                "DocumentProcessor._detect_type: cannot read header of '%s'",
                path.name,
            )
            header = b""

        if header.startswith(_PDF_MAGIC):
            return "pdf"

        if header.startswith(_XLSX_MAGIC):
            return "excel"

        # Compound Document File (legacy .xls, .doc, etc.)
        if header.startswith(b"\xd0\xcf\x11\xe0"):
            return "excel"

        # Extension fallback
        ext = path.suffix.lower()
        if ext in _PDF_EXTENSIONS:
            return "pdf"
        if ext in _EXCEL_EXTENSIONS:
            return "excel"

        return "unknown"
