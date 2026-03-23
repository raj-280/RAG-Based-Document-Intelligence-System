"""
excel_loader.py — Per-sheet Excel extraction with Markdown table formatting.

Extraction approach:
    pandas.read_excel() loads all sheets into DataFrames. For each sheet:
        1. Merged cells are forward-filled so every cell has a value
           (pandas and openpyxl leave merged region cells as NaN by default).
        2. The first non-empty row is treated as the column header.
        3. The DataFrame is rendered as a GitHub Markdown table — preserving
           the relational structure so the LLM can reason across columns.
        4. A plain-text summary (column names + row count) is appended after
           the table as a natural-language hint for embedding retrieval.

Why Markdown tables?
    Markdown tables are in the pre-training data of every modern LLM.
    They convey column-row relationships more reliably than raw CSV or
    space-aligned text, and the embedding model (BGE) handles them well.

Why forward-fill merged cells?
    Excel spreadsheets heavily use "merge and center" for group headers.
    Without forward-filling, every merged-region cell except the first
    becomes NaN — the LLM would see incomplete rows and misunderstand groups.

Output:
    List[Document] — one per sheet, content = markdown table + text summary.
"""

from __future__ import annotations

from pathlib import Path

from utils.logger import get_logger
from .pdf_loader import Document   # reuse the same dataclass

logger = get_logger(__name__)


class ExcelLoader:
    """
    Loads an Excel workbook (.xlsx / .xls / .xlsm) and returns one Document
    per non-empty worksheet.

    Each Document's content contains:
        - A GitHub Markdown table representing the sheet.
        - A plain-text summary: column names and total row count.

    Metadata per Document:
        source       (str):       Filename.
        sheet_name   (str):       Worksheet name.
        row_count    (int):       Number of data rows (excluding header).
        column_names (list[str]): Column header names.
        file_path    (str):       Absolute path to the source file.

    Usage:
        loader = ExcelLoader()
        docs = loader.load(Path("data.xlsx"))
        # docs[0].metadata["sheet_name"] == "Sheet1"

    Input:  pathlib.Path pointing to a .xlsx/.xls/.xlsm file.
    Output: List[Document] — one per non-empty sheet.
    """

    def load(self, path: Path) -> list[Document]:
        """
        Load all worksheets from an Excel file into Document objects.

        Steps:
            1. pandas.read_excel(sheet_name=None) loads every sheet.
            2. Each DataFrame is cleaned (forward-fill, drop all-NaN rows/cols).
            3. Converted to Markdown + summary via _sheet_to_content().
            4. Wrapped in a Document with provenance metadata.

        Empty sheets (0 rows after cleaning) are skipped with a debug log.

        Args:
            path (Path): Path to the Excel file.

        Returns:
            List[Document]: One Document per non-empty worksheet.
                            Empty list if the file cannot be opened.
        """
        path = Path(path)
        logger.info("ExcelLoader.load: opening '%s'", path.name)

        try:
            import pandas as pd  # type: ignore
        except ImportError as exc:
            logger.error("ExcelLoader.load: pandas not installed: %s", exc)
            return []

        try:
            all_sheets: dict = pd.read_excel(
                str(path),
                sheet_name=None,    # load ALL sheets
                header=0,           # row 0 = headers
                dtype=str,          # keep all values as strings — avoid float conversion artefacts
                na_filter=False,    # preserve empty strings rather than converting to NaN
                engine="openpyxl",  # openpyxl supports .xlsx/.xlsm; fallback to xlrd for .xls
            )
        except Exception as exc:
            # Try with xlrd engine for older .xls files
            try:
                import pandas as pd
                all_sheets = pd.read_excel(
                    str(path),
                    sheet_name=None,
                    header=0,
                    dtype=str,
                    na_filter=False,
                )
            except Exception as exc2:
                logger.error(
                    "ExcelLoader.load: cannot open '%s': %s | fallback error: %s",
                    path.name, exc, exc2,
                )
                return []

        documents: list[Document] = []

        for sheet_name, df in all_sheets.items():
            try:
                doc = self._process_sheet(df, sheet_name, path)
                if doc is not None:
                    documents.append(doc)
            except Exception as exc:
                logger.error(
                    "ExcelLoader.load: error processing sheet '%s' in '%s': %s",
                    sheet_name,
                    path.name,
                    exc,
                    exc_info=True,
                )

        logger.info(
            "ExcelLoader.load: '%s' — %d sheets extracted",
            path.name,
            len(documents),
        )
        return documents

    # ── Internal helpers ──────────────────────────────────────────────

    def _process_sheet(
        self,
        df,          # pd.DataFrame
        sheet_name: str,
        path: Path,
    ):
        """
        Clean a single sheet's DataFrame and convert it to a Document.

        Cleaning steps:
            1. Drop completely empty rows and columns (formatting artefacts).
            2. Forward-fill along axis=0 (columns) to handle merged cell regions.
               This propagates a group header across all columns it spans.
            3. Forward-fill along axis=1 (rows) to handle row-wise merged cells.
            4. Strip whitespace from all cell values.
            5. Replace empty strings / "nan" with "" for clean output.

        Args:
            df          : pandas DataFrame for this sheet (dtype=str, no NaN filter).
            sheet_name  : Worksheet name string.
            path        : Source file Path for metadata.

        Returns:
            Document | None: Document with Markdown content, or None if the
                             sheet has no data rows after cleaning.
        """
        import pandas as pd

        # Drop rows and columns that are entirely empty
        df = df.dropna(how="all").dropna(axis=1, how="all")

        if df.empty:
            logger.debug(
                "ExcelLoader._process_sheet: sheet '%s' is empty — skipping",
                sheet_name,
            )
            return None

        # Forward-fill to handle merged cells
        # ffill(axis=1) propagates row-merged cells across columns
        df = df.ffill(axis=1).ffill(axis=0)

        # Clean cell values: strip whitespace, normalise NaN strings
        df = df.map(
            lambda v: str(v).strip() if str(v).strip() not in ("nan", "None", "") else ""
        )

        column_names = [str(c).strip() for c in df.columns.tolist()]
        row_count = len(df)

        content = self._sheet_to_content(df, sheet_name, column_names)

        return Document(
            content=content,
            metadata={
                "source": path.name,
                "sheet_name": str(sheet_name),
                "row_count": row_count,
                "column_names": column_names,
                "file_path": str(path),
            },
        )

    def _sheet_to_content(
        self,
        df,
        sheet_name: str,
        column_names: list[str],
    ) -> str:
        """
        Render a cleaned DataFrame as Markdown table + plain text summary.

        Output format:
            ## Sheet: {sheet_name}

            | Col1 | Col2 | ... |
            |------|------|-----|
            | val  | val  | ... |
            ...

            Summary: {row_count} rows × {col_count} columns.
            Columns: Col1, Col2, ...

        Why append a text summary?
            The Markdown table is ideal for LLM reasoning, but the embedding
            model may not fully tokenise table structure. The plain-text
            summary ensures column names are captured in the dense embedding
            even for large tables where the header is far from the bottom rows.

        Args:
            df           : Cleaned pandas DataFrame.
            sheet_name   : Worksheet name for the heading.
            column_names : Header row values.

        Returns:
            str: Combined Markdown table + summary string.
        """
        lines: list[str] = [f"## Sheet: {sheet_name}", ""]

        # ── Markdown table ────────────────────────────────────────────
        # Header row
        header = "| " + " | ".join(self._escape_md(c) for c in column_names) + " |"
        separator = "|" + "|".join(["---"] * len(column_names)) + "|"
        lines.extend([header, separator])

        # Data rows — limit to 500 rows to keep chunk sizes manageable
        max_rows = 500
        for _, row in df.head(max_rows).iterrows():
            cells = [self._escape_md(str(v)) for v in row.values]
            lines.append("| " + " | ".join(cells) + " |")

        if len(df) > max_rows:
            lines.append(
                f"\n*... {len(df) - max_rows} additional rows not shown ...*"
            )

        # ── Plain text summary ────────────────────────────────────────
        lines.extend([
            "",
            f"Summary: {len(df)} rows × {len(column_names)} columns.",
            f"Columns: {', '.join(column_names)}",
        ])

        return "\n".join(lines)

    @staticmethod
    def _escape_md(text: str) -> str:
        """
        Escape pipe characters in cell values so they don't break Markdown tables.

        Also collapses internal newlines (multi-line cells) to spaces.

        Args:
            text (str): Cell value string.

        Returns:
            str: Markdown-safe cell string.
        """
        return text.replace("|", "\\|").replace("\n", " ").strip()
