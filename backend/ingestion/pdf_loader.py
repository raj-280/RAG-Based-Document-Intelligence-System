"""
pdf_loader.py — Per-page PDF text, table, and OCR extraction.

Extraction strategy per page (three complementary passes):
    1. Text layer  — PyMuPDF (fitz) reads the embedded text stream. Fast,
                     accurate for digital PDFs. Preserves reading order.
    2. Tables      — pdfplumber extracts tabular data and converts it to
                     GitHub-Flavoured Markdown. Tables are structural info
                     that pure text extraction scrambles; preserving them as
                     markdown means the LLM can reason about rows/columns.
    3. Image OCR   — For every raster image embedded in the page, PyMuPDF
                     extracts the pixmap, PIL converts it to a format
                     pytesseract can read, and the OCR text is wrapped in
                     "[IMAGE_TEXT: ...]" so downstream models know its origin.

Why one Document per page?
    Page-granularity metadata (page_number) lets the retriever cite exact
    page references in answers. It also keeps chunk sizes predictable —
    very long pages get split by the chunker, but we never accidentally
    merge two pages' context into one chunk.

Error handling:
    Each page extraction is wrapped in a try/except. If any page fails
    (corrupt byte stream, DRM restriction, etc.) the error is logged and
    the loop continues — a partial document is better than no document.

Output:
    List[Document] — one per page, content = text + tables + OCR combined.
"""

from __future__ import annotations

import io
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from utils.logger import get_logger
from config.settings import settings

logger = get_logger(__name__)


@dataclass
class Document:
    """
    A single unit of extracted content from a source file.

    Used as the common data-transfer object between loaders and the
    DocumentProcessor / HierarchicalChunker.

    Attributes:
        content  : Full extracted text for this document unit (page/sheet).
        metadata : Arbitrary key-value pairs describing provenance.
                   Standard keys: source (str), page_number (int),
                   sheet_name (str), row_count (int).
    """

    content: str
    metadata: dict = field(default_factory=dict)


class PDFLoader:
    """
    Loads a PDF file and returns one Document per page.

    Each page's content is the concatenation of:
        - Plain text extracted by PyMuPDF.
        - Tables converted to Markdown by pdfplumber (if any).
        - OCR text from embedded images, wrapped in "[IMAGE_TEXT: ...]".

    Usage:
        loader = PDFLoader()
        docs = loader.load(Path("report.pdf"))
        # docs[0].metadata["page_number"] == 1

    Input:  pathlib.Path pointing to a .pdf file.
    Output: List[Document] — ordered by page number, 1-indexed.
    """

    # OCR render resolution: 200 DPI balances accuracy vs. processing speed.
    # 300 DPI gives marginally better OCR but uses 2.25× more pixels.
    _OCR_DPI = 200

    def load(self, path: Path) -> list[Document]:
        """
        Extract all pages from a PDF into Document objects.

        Iterates pages in order. Each page goes through the three-pass
        extraction pipeline. Exceptions on individual pages are caught,
        logged, and skipped — the method always returns at least an
        empty list rather than raising.

        Args:
            path (Path): Absolute or relative path to the .pdf file.

        Returns:
            List[Document]: One Document per page. Empty list if the file
                            cannot be opened at all.
        """
        path = Path(path)
        logger.info("PDFLoader.load: opening '%s'", path.name)

        try:
            import fitz  # PyMuPDF
        except ImportError as exc:
            logger.error("PDFLoader.load: PyMuPDF not installed: %s", exc)
            return []

        documents: list[Document] = []

        try:
            pdf = fitz.open(str(path))
        except Exception as exc:
            logger.error("PDFLoader.load: cannot open '%s': %s", path.name, exc)
            return []

        total_pages = len(pdf)
        logger.info("PDFLoader.load: '%s' has %d pages", path.name, total_pages)

        for page_index in range(total_pages):
            page_number = page_index + 1
            try:
                page = pdf[page_index]
                content = self._extract_page(page, page_number, path)
                doc = Document(
                    content=content,
                    metadata={
                        "source": path.name,
                        "page_number": page_number,
                        "total_pages": total_pages,
                        "file_path": str(path),
                    },
                )
                documents.append(doc)
                logger.debug(
                    "PDFLoader.load: page %d/%d — %d chars extracted",
                    page_number,
                    total_pages,
                    len(content),
                )
            except Exception as exc:
                # Non-fatal: log and continue with remaining pages
                logger.error(
                    "PDFLoader.load: error on page %d of '%s': %s",
                    page_number,
                    path.name,
                    exc,
                    exc_info=True,
                )

        pdf.close()
        logger.info(
            "PDFLoader.load: completed '%s' — %d/%d pages extracted",
            path.name,
            len(documents),
            total_pages,
        )
        return documents

    # ── Internal extraction helpers ───────────────────────────────────

    def _extract_page(self, page: Any, page_number: int, path: Path) -> str:
        """
        Run three-pass extraction on a single PDF page and combine results.

        Pass 1 — text layer via PyMuPDF:
            page.get_text("text") reads the PDF character stream in reading
            order. Returns "" for purely image-based pages.

        Pass 2 — tables via pdfplumber:
            Opens the same file independently, seeks to the matching page,
            extracts tables, and formats each as a Markdown table using
            _table_to_markdown(). pdfplumber uses coordinate geometry to
            identify table cells — it correctly handles merged cells and
            multi-line cells that confuse pure text extraction.

        Pass 3 — image OCR via pytesseract:
            Iterates over all image objects embedded in the page. Each is
            rendered to a pixmap, converted to a PIL Image, and passed to
            pytesseract. OCR text is wrapped in "[IMAGE_TEXT: ...]" so
            downstream models can distinguish OCR from clean text.

        Args:
            page        : fitz.Page object.
            page_number : 1-based page index (for pdfplumber alignment).
            path        : Original file path (needed for pdfplumber).

        Returns:
            str: Combined content string for this page.
        """
        parts: list[str] = []

        # ── Pass 1: Text layer ────────────────────────────────────────
        text_content = self._extract_text(page)
        if text_content.strip():
            parts.append(text_content)

        # ── Pass 2: Tables ────────────────────────────────────────────
        table_content = self._extract_tables(path, page_number)
        if table_content.strip():
            parts.append(table_content)

        # ── Pass 3: Images with context (Gemini + OCR + above/below text) ────
        try:
            image_blocks = self._extract_images_with_context(
                page, page_number, path.name
            )
            if not hasattr(self, "_image_blocks"):
                self._image_blocks = []
            self._image_blocks.extend(image_blocks)

            # Add image content to page text so it is also chunked with page text
            for block in image_blocks:
                combined = "\n".join(filter(None, [
                    block.get("text_above", ""),
                    block.get("summary", ""),
                    block.get("ocr_text", ""),
                    block.get("text_below", ""),
                ]))
                if combined.strip():
                    parts.append(combined)
        except ValueError as exc:
            # GEMINI_API_KEY missing — re-raise so ingest_file reports clearly
            raise
        except Exception as exc:
            logger.error(
                "PDFLoader._extract_page: image extraction failed on page %d: %s",
                page_number, exc, exc_info=True,
            )

        return "\n\n".join(parts)

    def _extract_text(self, page: Any) -> str:
        """
        Extract the text layer from a fitz.Page using PyMuPDF.

        Technique: get_text("text") returns text in reading order, respecting
        the PDF's character coordinate system. This handles multi-column
        layouts better than raw stream parsing.

        Args:
            page: fitz.Page object.

        Returns:
            str: Raw text content of the page (may be empty for image pages).
        """
        try:
            return page.get_text("text") or ""
        except Exception as exc:
            logger.warning("PDFLoader._extract_text: fitz error: %s", exc)
            return ""

    def _extract_tables(self, path: Path, page_number: int) -> str:
        """
        Extract tables from a specific page using pdfplumber and format as Markdown.

        Why pdfplumber for tables?
            pdfplumber uses bounding-box geometry to identify table grid lines
            and cell boundaries. It correctly reconstructs multi-column tables
            that PyMuPDF's text extraction would render as jumbled characters.

        Why Markdown format?
            LLMs trained on code and documentation understand Markdown tables
            natively. A Markdown table preserves the column/row relationship
            that is the semantic content of the table.

        Args:
            path        (Path): PDF file path (pdfplumber needs its own handle).
            page_number (int):  1-based page number.

        Returns:
            str: Markdown-formatted tables, separated by newlines. Empty string
                 if no tables exist or pdfplumber fails.
        """
        try:
            import pdfplumber  # type: ignore

            tables_md: list[str] = []
            with pdfplumber.open(str(path)) as pdf:
                if page_number > len(pdf.pages):
                    return ""
                plumber_page = pdf.pages[page_number - 1]
                tables = plumber_page.extract_tables() or []
                for table in tables:
                    md = self._table_to_markdown(table)
                    if md:
                        tables_md.append(md)
            return "\n\n".join(tables_md)
        except Exception as exc:
            logger.debug("PDFLoader._extract_tables: pdfplumber failed on page %d: %s", page_number, exc)
            return ""

    @staticmethod
    def _table_to_markdown(table: list[list]) -> str:
        """
        Convert a pdfplumber table (list of rows) to a GitHub Markdown table.

        pdfplumber returns tables as list[list[str|None]]. None cells (empty)
        are replaced with empty strings. The first row is treated as the header.

        Format produced:
            | Col1 | Col2 | Col3 |
            |------|------|------|
            | val1 | val2 | val3 |

        Args:
            table (list[list]): Rows from pdfplumber.extract_tables()[i].
                                Each row is a list of cell strings or None.

        Returns:
            str: Markdown table string, or "" if the table has < 2 rows.
        """
        if not table or len(table) < 2:
            return ""

        def clean_cell(cell) -> str:
            if cell is None:
                return ""
            return str(cell).replace("\n", " ").replace("|", "\\|").strip()

        rows = [[clean_cell(c) for c in row] for row in table]
        # Normalise column count (some pdfplumber rows have ragged lengths)
        max_cols = max(len(row) for row in rows)
        rows = [row + [""] * (max_cols - len(row)) for row in rows]

        header = "| " + " | ".join(rows[0]) + " |"
        separator = "|" + "|".join(["---"] * max_cols) + "|"
        body_rows = ["| " + " | ".join(row) + " |" for row in rows[1:]]

        return "\n".join([header, separator] + body_rows)


    def _extract_images_with_context(
        self,
        page: Any,
        page_number: int,
        source_name: str,
    ) -> list[dict]:
        """
        Extract every image on a PDF page with surrounding text context,
        Gemini Vision summary, and Tesseract OCR text.

        For each image found on the page this method:
            1. Locates the nearest text block above the image bbox.
            2. Locates the nearest text block below the image bbox.
            3. Calls Gemini 1.5 Flash Vision API to describe the image.
            4. Runs Tesseract OCR to extract any text embedded in the image.
            5. Saves the image as a PNG file to settings.IMAGE_DIR.

        Text above/below detection technique:
            fitz page.get_text("blocks") returns all content blocks with
            bounding boxes (x0, y0, x1, y1). Text blocks have block_type=0.
            "Above" = text block with the largest y1 still less than image y0.
            "Below" = text block with the smallest y0 still greater than image y1.

        Gemini Vision technique:
            The image is base64-encoded and sent as inline_data to
            gemini-1.5-flash generate_content(). The prompt asks for a
            detailed description including chart values, trends, and labels.
            Requires GEMINI_API_KEY in .env. Raises ValueError if key is missing.

        OCR technique:
            PIL Image is passed to pytesseract.image_to_string().
            Requires Tesseract binary installed on the OS.
            Logs install instructions if unavailable; sets placeholder text.

        Args:
            page        (fitz.Page): The PDF page object.
            page_number (int):       1-based page number for metadata.
            source_name (str):       PDF filename for image_id generation.

        Returns:
            list[dict]: One dict per image found. Keys:
                text_above  (str): Nearest text block above, up to 300 chars.
                summary     (str): Gemini Vision description, or error tag.
                ocr_text    (str): Tesseract OCR result, or error tag.
                text_below  (str): Nearest text block below, up to 300 chars.
                image_id    (str): Filesystem-safe unique identifier.
                image_path  (str): Relative path to the saved PNG, or "" on save failure.
                page_number (int): Page number this image came from.
            Returns [] if the page has no images.
        """
        import re
        import base64

        results: list[dict] = []

        # Validate Gemini key before processing any images on this page
        if not settings.GEMINI_API_KEY:
            raise ValueError(
                "GEMINI_API_KEY not set in .env. "
                "Required for image summarization. "
                "Add it to backend/.env and restart the server."
            )

        # Get all content blocks with bounding boxes for above/below detection
        try:
            all_blocks = page.get_text("blocks")
            # block format: (x0, y0, x1, y1, text, block_no, block_type)
            # block_type 0 = text, 1 = image
            text_blocks = [b for b in all_blocks if b[6] == 0 and b[4].strip()]
        except Exception as exc:
            logger.error(
                "PDFLoader._extract_images_with_context: "
                "failed to get text blocks on page %d: %s",
                page_number, exc,
            )
            text_blocks = []

        # Build filesystem-safe base for image_id
        safe_source = re.sub(r"[^a-zA-Z0-9]", "_", source_name)

        doc = page.parent
        image_list = page.get_images(full=True)

        if not image_list:
            return []

        for img_index, img_info in enumerate(image_list):
            xref = img_info[0]
            image_id = f"{safe_source}_p{page_number}_i{img_index}"

            try:
                # ── Extract raw image bytes ───────────────────────────
                img_data = doc.extract_image(xref)
                img_bytes = img_data["image"]

                from PIL import Image as PILImage  # type: ignore
                pil_image = PILImage.open(io.BytesIO(img_bytes))
                if pil_image.mode not in ("RGB", "L"):
                    pil_image = pil_image.convert("RGB")

                # Get image bounding box from the page
                img_bbox = self._get_image_bbox(page, xref)
                img_y0 = img_bbox[1] if img_bbox else 0
                img_y1 = img_bbox[3] if img_bbox else 0

                # ── Text above ───────────────────────────────────────
                text_above = self._get_text_above(text_blocks, img_y0)

                # ── Text below ───────────────────────────────────────
                text_below = self._get_text_below(text_blocks, img_y1)

                # ── Gemini Vision summary ─────────────────────────────
                # Wait between calls to respect Gemini free tier rate limits.
                # Free tier: 20 requests/day for gemini-2.5-flash.
                # If we get 429, the error message tells us how long to wait —
                # we parse that and sleep accordingly before retrying once.
                import time
                if img_index > 0:
                    time.sleep(3)   # 3s gap between images
                summary = self._call_gemini_vision(pil_image, image_id)

                # ── OCR removed — Groq vision handles text extraction ─────
                ocr_text = ""

                # ── Save image to disk ────────────────────────────────────
                image_path = self._save_image(pil_image, image_id)

                results.append({
                    "text_above":   text_above,
                    "summary":      summary,
                    "ocr_text":     ocr_text,
                    "text_below":   text_below,
                    "image_id":     image_id,
                    "image_path":   image_path,
                    "page_number":  page_number,
                })
                logger.debug(
                    "PDFLoader._extract_images_with_context: processed image %s",
                    image_id,
                )

            except Exception as exc:
                logger.error(
                    "PDFLoader._extract_images_with_context: "
                    "failed on image %s: %s", image_id, exc, exc_info=True,
                )
                # Continue to the next image — one failure must not stop the rest

        return results

    @staticmethod
    def _get_image_bbox(page: Any, xref: int):
        """
        Find the bounding box of an image on the page by its xref.

        Iterates through page.get_image_info() to match the xref and
        return (x0, y0, x1, y1) bounding box coordinates.

        Args:
            page (fitz.Page): The page containing the image.
            xref (int):       The xref of the image XObject.

        Returns:
            tuple | None: (x0, y0, x1, y1) or None if not found.
        """
        try:
            for img_info in page.get_image_info(xrefs=True):
                if img_info.get("xref") == xref:
                    bbox = img_info.get("bbox")
                    if bbox:
                        return tuple(bbox)
        except Exception as exc:
            logger.debug("PDFLoader._get_image_bbox: xref %d error: %s", xref, exc)
        return None

    @staticmethod
    def _get_text_above(text_blocks: list, img_y0: float) -> str:
        """
        Find the text block immediately above the image and return its text.

        Searches all text blocks for the one whose bottom edge (y1) is the
        largest value still less than the image top edge (img_y0).
        Returns up to 300 characters of that block's text.

        Args:
            text_blocks (list):  All text blocks from page.get_text("blocks").
            img_y0      (float): Top y-coordinate of the image bounding box.

        Returns:
            str: Text content up to 300 chars, or "" if none found above.
        """
        best_text = ""
        best_y1 = -1.0
        for block in text_blocks:
            _, _, _, y1, text, _, _ = block
            if y1 < img_y0 and y1 > best_y1:
                best_y1 = y1
                best_text = text.strip()
        return best_text[:300]

    @staticmethod
    def _get_text_below(text_blocks: list, img_y1: float) -> str:
        """
        Find the text block immediately below the image and return its text.

        Searches all text blocks for the one whose top edge (y0) is the
        smallest value still greater than the image bottom edge (img_y1).
        Returns up to 300 characters of that block's text.

        Args:
            text_blocks (list):  All text blocks from page.get_text("blocks").
            img_y1      (float): Bottom y-coordinate of the image bounding box.

        Returns:
            str: Text content up to 300 chars, or "" if none found below.
        """
        best_text = ""
        best_y0 = float("inf")
        for block in text_blocks:
            _, y0, _, _, text, _, _ = block
            if y0 > img_y1 and y0 < best_y0:
                best_y0 = y0
                best_text = text.strip()
        return best_text[:300]

    def _call_gemini_vision(self, pil_image: Any, image_id: str) -> str:
        """
        Generate a detailed image description using Groq's LLaMA 4 Scout vision model.

        Technique: Groq vision API with base64 image input.
            LLaMA 4 Scout (llama-4-scout-17b-16e-instruct) supports multimodal
            input — it accepts images as base64-encoded data URLs alongside text.
            Groq is already configured in the project (GROQ_API_KEY in .env),
            completely free, no daily rate limits, and gives high quality descriptions
            comparable to Gemini.

        Why Groq over Gemini for vision?
            - No daily quota limits (Gemini free tier: 20/day)
            - Already integrated — no new API key needed
            - LLaMA 4 Scout gives detailed, accurate image descriptions
            - Much faster response times than Gemini

        Args:
            pil_image (PIL.Image): The image to describe.
            image_id  (str):       Image identifier for error logging.

        Returns:
            str: Detailed image description, or "[VISION ERROR: {reason}]"
                 if the API call fails. Never raises.
        """
        try:
            import base64
            from groq import Groq  # type: ignore

            # Resize image before sending — large images cause write timeouts.
            # Groq base64 limit is 4MB. Resizing to max 1024px keeps it well under.
            max_size = 1024
            if pil_image.width > max_size or pil_image.height > max_size:
                pil_image = pil_image.copy()
                pil_image.thumbnail((max_size, max_size))

            # Convert PIL image to base64 data URL
            buffered = io.BytesIO()
            pil_image.save(buffered, format="PNG")
            img_b64 = base64.b64encode(buffered.getvalue()).decode("utf-8")
            data_url = f"data:image/png;base64,{img_b64}"

            # Set longer timeout — large images take time to upload
            client = Groq(api_key=settings.GROQ_API_KEY, timeout=120.0)

            response = client.chat.completions.create(
                model="meta-llama/llama-4-scout-17b-16e-instruct",
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image_url",
                                "image_url": {"url": data_url},
                            },
                            {
                                "type": "text",
                                "text": (
                                    "Describe this image in detail. "
                                    "If it is a chart or graph, state the chart type, "
                                    "all axis labels, all data values visible, and the main trend. "
                                    "If it is a diagram, describe all components and their relationships. "
                                    "If it is a photo or illustration, describe what is shown including "
                                    "colors, objects, people, and setting. "
                                    "Be specific with any numbers, labels, or text visible in the image. "
                                    "Keep the description under 200 words."
                                ),
                            },
                        ],
                    }
                ],
                max_tokens=300,
                temperature=0.1,
            )

            summary = response.choices[0].message.content.strip()
            logger.debug(
                "PDFLoader._call_gemini_vision: %s — %d chars via Groq",
                image_id, len(summary),
            )
            return summary

        except Exception as exc:
            msg = f"[VISION ERROR: {exc}]"
            logger.error(
                "PDFLoader._call_gemini_vision: Groq vision failed for '%s': %s",
                image_id, exc, exc_info=True,
            )
            return msg

    def _save_image(self, pil_image: Any, image_id: str) -> str:
        """
        Save a PIL image as a PNG file to settings.IMAGE_DIR.

        The directory is guaranteed to exist because ensure_dirs() creates
        it at server startup before any ingestion can happen.

        Args:
            pil_image (PIL.Image): The image to save.
            image_id  (str):       Used as the filename stem (already sanitised).

        Returns:
            str: Relative path to the saved file, e.g. "data/images/report_pdf_p3_i0.png".
                 Returns "" if saving fails so the caller stores "" in metadata
                 and the image endpoint will correctly return 404 for this id.
        """
        image_path = settings.IMAGE_DIR / f"{image_id}.png"
        try:
            pil_image.save(str(image_path), format="PNG")
            logger.debug("PDFLoader._save_image: saved '%s'", image_path)
            return str(image_path)
        except Exception as exc:
            logger.error(
                "PDFLoader._save_image: failed to save '%s': %s",
                image_path, exc, exc_info=True,
            )
            return ""

    def get_image_blocks(self) -> list[dict]:
        """
        Return all image blocks collected during the most recent load() call.

        Called by DocumentProcessor.get_image_blocks() which is in turn
        called by RAGChain.ingest_file() after process_file() completes.

        Returns:
            list[dict]: Collected image block dicts with keys:
                text_above, summary, ocr_text, text_below,
                image_id, image_path, page_number.
                Empty list if no images were found or load() not yet called.
        """
        return getattr(self, "_image_blocks", [])

    def reset_image_blocks(self) -> None:
        """
        Clear the collected image blocks before processing a new file.

        Must be called by RAGChain.ingest_file() after get_image_blocks()
        to ensure stale image data from a previous file does not leak
        into the next ingestion run.

        Returns:
            None
        """
        self._image_blocks = []