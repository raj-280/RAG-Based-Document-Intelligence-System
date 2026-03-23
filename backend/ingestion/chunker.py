"""
chunker.py — Hierarchical small-to-big chunking for the RAG pipeline.

Technique: Small-to-Big Retrieval (Luu et al., 2023; widely adopted after
LlamaIndex popularised the pattern).

    The key insight: vector search works best on SHORT, focused text units
    (Level 3 — 150 chars). But sending a 150-char snippet to the LLM loses
    surrounding context. Solution: embed small chunks for retrieval, but
    at generation time walk up the parent tree and return the Level 1 parent
    (1000 chars) as LLM context.

    Benefits:
    - High retrieval precision (small chunks are specific).
    - High generation quality (LLM sees the full surrounding context).
    - No duplication penalty — each piece of text is stored once per level.

Three-level hierarchy per document:
    Level 1 (≈1000 chars): Split at detected headings or CHUNK_SIZE_LARGE.
                            These are the "parent context" units sent to LLM.
    Level 2 (≈400 chars) : Split each L1 into medium paragraphs.
    Level 3 (≈150 chars) : Split each L2 into fine-grained sentences.
                            ONLY L3 chunks are embedded and put in the vector DB.

Parent tracking:
    Each Chunk carries parent_id linking it to its parent level chunk.
    get_level1_context(l3_id) walks L3→L2→L1 in O(1) dict lookups.

Persistence:
    level1_store and level2_store are serialised with pickle so they
    survive server restarts without re-ingesting documents.
"""

from __future__ import annotations

import pickle
import re
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from config.settings import settings
from utils.logger import get_logger
from .pdf_loader import Document

logger = get_logger(__name__)

# Heading detection patterns (Markdown headings, ALL-CAPS lines, numbered sections)
_HEADING_RE = re.compile(
    r"^(?:#{1,6}\s+|[A-Z][A-Z\s]{3,}$|\d+\.\s+[A-Z])",
    re.MULTILINE,
)
# Sentence boundary pattern (end-of-sentence punctuation followed by whitespace)
_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+|\n{2,}")


@dataclass
class Chunk:
    """
    A single text chunk in the hierarchical chunking tree.

    Attributes:
        chunk_id  : UUID4 string — globally unique, stable identifier.
        text      : The chunk's text content.
        level     : Hierarchy level. 1 = large parent, 2 = medium, 3 = small leaf.
        parent_id : chunk_id of the parent chunk (None for Level 1).
        metadata  : Provenance data copied from the source Document.
                    Keys: source, page_number, sheet_name, etc.
    """

    chunk_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    text: str = ""
    level: int = 3
    parent_id: Optional[str] = None
    metadata: dict = field(default_factory=dict)

    def to_metadata(self) -> dict:
        """
        Serialise chunk fields to a flat dict for Pinecone vector metadata.

        Pinecone metadata must be flat key-value pairs (no nested dicts).
        Large fields like 'text' are included so we can reconstruct the
        chunk from Pinecone results without a secondary store.

        Returns:
            dict: Flat metadata dict safe for Pinecone upsert.
        """
        flat = dict(self.metadata)
        flat.update({
            "chunk_id": self.chunk_id,
            "level": self.level,
            "parent_id": self.parent_id or "",
            "text": self.text,
        })
        return flat


class HierarchicalChunker:
    """
    Produces a three-level chunk hierarchy from Document objects.

    Only Level 3 (leaf) chunks are returned from chunk_document() —
    these are the chunks that go into the vector store and BM25 index.

    Level 1 and 2 chunks are kept in in-memory dicts (stores) and can
    be persisted to / restored from disk via save_stores() / load_stores().

    Usage:
        chunker = HierarchicalChunker()
        l3_chunks = chunker.chunk_document(docs, source="report.pdf")
        parent_context = chunker.get_level1_context(l3_chunks[0].chunk_id)
        chunker.save_stores(Path("data/bm25_index/chunker_stores.pkl"))

    Input:  List[Document] from PDFLoader / ExcelLoader.
    Output: List[Chunk]   — Level 3 (leaf) chunks only.
    """

    def __init__(self) -> None:
        """
        Initialise empty parent-context stores.

        level1_store: {chunk_id: text}
            Maps L1 chunk IDs to their full text. Consulted at generation
            time to expand a L3 result to its full parent context.

        level2_store: {chunk_id: (text, l1_parent_id)}
            Maps L2 chunk IDs to their text and their L1 parent ID.
            Used as the intermediate step in L3→L2→L1 context walk.
        """
        self.level1_store: dict[str, str] = {}
        self.level2_store: dict[str, tuple[str, str]] = {}   # {l2_id: (text, l1_id)}

    def chunk_document(
        self,
        documents: list[Document],
        source: str = "",
    ) -> list[Chunk]:
        """
        Convert a list of Document objects into Level 3 Chunk objects.

        Process per document:
            1. Split document.content into L1 chunks (heading-aware).
            2. For each L1 chunk, split into L2 chunks (medium sentences).
            3. For each L2 chunk, split into L3 chunks (small sentences).
            4. Store L1 in level1_store, L2 in level2_store.
            5. Collect and return all L3 chunks.

        Metadata from the source Document is propagated into every descendant
        chunk so retrieval results carry full provenance (source file, page, etc.).

        Args:
            documents (list[Document]): Loaded documents (one per page/sheet).
            source    (str):            Filename override for metadata.
                                         If empty, uses document.metadata["source"].

        Returns:
            list[Chunk]: All Level 3 (leaf) chunks across all documents.
                         These are the chunks to embed and index.
        """
        all_l3: list[Chunk] = []

        for doc in documents:
            doc_source = source or doc.metadata.get("source", "unknown")
            l3_for_doc = self._chunk_one_document(doc, doc_source)
            all_l3.extend(l3_for_doc)

        logger.info(
            "HierarchicalChunker.chunk_document: '%s' → %d L3 chunks, "
            "%d L1 entries, %d L2 entries in store",
            source or "multiple",
            len(all_l3),
            len(self.level1_store),
            len(self.level2_store),
        )
        return all_l3

    def get_level1_context(self, l3_chunk_id: str) -> str:
        """
        Walk the chunk hierarchy from a L3 leaf up to its L1 parent context.

        Used at generation time: the retriever returns L3 chunk IDs,
        and before building the LLM prompt we expand each to its L1 parent
        text so the model sees a full section's context.

        Walk path: L3 chunk_id → find L2 parent_id in L2 chunk → find L1 text

        Since Level 3 chunks carry parent_id pointing to their L2 parent,
        and level2_store maps L2 IDs to (text, l1_id), we can walk the
        hierarchy in two O(1) dict lookups.

        Args:
            l3_chunk_id (str): chunk_id of a Level 3 chunk.

        Returns:
            str: Level 1 parent text (full section context), or empty string
                 if the parent chain is broken (e.g., stores not loaded).
        """
        # We need the L2 parent ID — we'll scan level2_store for the L3's parent.
        # Since Chunk objects don't stay in memory after chunk_document(), we
        # store a reverse lookup: level3_to_l2 is populated during chunking.
        l2_id = self._l3_to_l2.get(l3_chunk_id)
        if not l2_id:
            logger.debug(
                "HierarchicalChunker.get_level1_context: no L2 mapping for L3='%s'",
                l3_chunk_id,
            )
            return ""

        l2_entry = self.level2_store.get(l2_id)
        if not l2_entry:
            logger.debug(
                "HierarchicalChunker.get_level1_context: L2 '%s' not in store",
                l2_id,
            )
            return ""

        _, l1_id = l2_entry
        l1_text = self.level1_store.get(l1_id, "")

        if not l1_text:
            logger.debug(
                "HierarchicalChunker.get_level1_context: L1 '%s' not in store",
                l1_id,
            )
        return l1_text

    def save_stores(self, path: Path) -> None:
        """
        Serialise level1_store, level2_store, and the L3→L2 reverse index to disk.

        Called after ingest_file() so that parent context data survives
        server restarts. Without this, get_level1_context() would return ""
        for all previously ingested documents.

        Args:
            path (Path): File path for the pickle file (e.g., data/bm25_index/chunker_stores.pkl).

        Returns:
            None
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "level1_store": self.level1_store,
            "level2_store": self.level2_store,
            "l3_to_l2": self._l3_to_l2,
        }
        with open(path, "wb") as fh:
            pickle.dump(data, fh)
        logger.info(
            "HierarchicalChunker.save_stores: saved %d L1, %d L2, %d L3→L2 mappings to '%s'",
            len(self.level1_store),
            len(self.level2_store),
            len(self._l3_to_l2),
            path,
        )

    def load_stores(self, path: Path) -> None:
        """
        Restore level1_store, level2_store, and L3→L2 index from a pickle file.

        Called once at server startup by RAGChain.__init__() if the stores
        file exists. Enables get_level1_context() without re-ingesting documents.

        Args:
            path (Path): File path to the previously saved pickle file.

        Returns:
            None. Silently no-ops if the file doesn't exist.
        """
        path = Path(path)
        if not path.exists():
            logger.info(
                "HierarchicalChunker.load_stores: no stores file at '%s' — starting fresh",
                path,
            )
            return

        try:
            with open(path, "rb") as fh:
                data = pickle.load(fh)
            self.level1_store = data.get("level1_store", {})
            self.level2_store = data.get("level2_store", {})
            self._l3_to_l2 = data.get("l3_to_l2", {})
            logger.info(
                "HierarchicalChunker.load_stores: loaded %d L1, %d L2, %d L3→L2 from '%s'",
                len(self.level1_store),
                len(self.level2_store),
                len(self._l3_to_l2),
                path,
            )
        except Exception as exc:
            logger.error(
                "HierarchicalChunker.load_stores: failed to load '%s': %s — resetting stores",
                path,
                exc,
            )
            self.level1_store = {}
            self.level2_store = {}
            self._l3_to_l2 = {}

    # ── Private helpers ───────────────────────────────────────────────

    @property
    def _l3_to_l2(self) -> dict[str, str]:
        """Lazy-initialised reverse lookup: L3 chunk_id → L2 chunk_id."""
        if not hasattr(self, "__l3_to_l2"):
            self.__l3_to_l2: dict[str, str] = {}
        return self.__l3_to_l2

    @_l3_to_l2.setter
    def _l3_to_l2(self, value: dict) -> None:
        self.__l3_to_l2 = value

    def _chunk_one_document(
        self,
        doc: Document,
        source: str,
    ) -> list[Chunk]:
        """
        Build the full L1→L2→L3 tree for a single Document.

        Args:
            doc    : Source Document with content + metadata.
            source : Filename string for metadata propagation.

        Returns:
            list[Chunk]: All L3 leaf chunks for this document.
        """
        base_metadata = {
            "source": source,
            "page_number": doc.metadata.get("page_number", 0),
            "sheet_name": doc.metadata.get("sheet_name", ""),
        }

        l3_chunks: list[Chunk] = []
        l1_texts = self._split_level1(doc.content)

        for l1_text in l1_texts:
            if not l1_text.strip():
                continue

            l1_id = str(uuid.uuid4())
            self.level1_store[l1_id] = l1_text

            l2_texts = self._split_sentences(l1_text, settings.CHUNK_SIZE_MEDIUM)
            for l2_text in l2_texts:
                if not l2_text.strip():
                    continue

                l2_id = str(uuid.uuid4())
                self.level2_store[l2_id] = (l2_text, l1_id)

                l3_texts = self._split_sentences(l2_text, settings.CHUNK_SIZE_SMALL)
                for l3_text in l3_texts:
                    if not l3_text.strip():
                        continue

                    l3_id = str(uuid.uuid4())
                    self._l3_to_l2[l3_id] = l2_id

                    chunk = Chunk(
                        chunk_id=l3_id,
                        text=l3_text.strip(),
                        level=3,
                        parent_id=l2_id,
                        metadata=dict(base_metadata),
                    )
                    l3_chunks.append(chunk)

        return l3_chunks

    def _split_level1(self, text: str) -> list[str]:
        """
        Split document text into L1 chunks at heading boundaries or CHUNK_SIZE_LARGE.

        Strategy:
            1. Find all positions in the text that match a heading pattern
               (Markdown #, ALL CAPS lines, numbered sections).
            2. Split at those positions to preserve section integrity.
            3. If a resulting section exceeds CHUNK_SIZE_LARGE, further split
               it with _split_sentences() at the large chunk size.

        Why preserve headings?
            Headings are natural semantic boundaries. A chunk that spans
            two sections ("Methodology" + "Results") forces the retriever to
            embed mixed-topic text, degrading retrieval precision.

        Args:
            text (str): Full document text (one Document's content).

        Returns:
            list[str]: L1 text units, each ≤ CHUNK_SIZE_LARGE (approximately).
        """
        if not text.strip():
            return []

        # Find heading positions
        heading_positions = [m.start() for m in _HEADING_RE.finditer(text)]

        if not heading_positions:
            # No headings detected — use pure size-based splitting
            return self._split_sentences(text, settings.CHUNK_SIZE_LARGE)

        # Split at heading boundaries
        sections: list[str] = []
        starts = [0] + heading_positions
        for i, start in enumerate(starts):
            end = heading_positions[i] if i < len(heading_positions) else len(text)
            section = text[start:end].strip()
            if section:
                sections.append(section)

        # Sub-split any section that's too large
        result: list[str] = []
        for section in sections:
            if len(section) <= settings.CHUNK_SIZE_LARGE:
                result.append(section)
            else:
                result.extend(self._split_sentences(section, settings.CHUNK_SIZE_LARGE))

        return [s for s in result if s.strip()]

    @staticmethod
    def _split_sentences(text: str, target_size: int) -> list[str]:
        """
        Split text into chunks near target_size using sentence boundaries.

        Algorithm:
            1. Tokenise into sentence units via _SENTENCE_BOUNDARY regex.
            2. Greedily accumulate sentences until the buffer would exceed
               target_size.
            3. When the buffer is full, emit it and start a new one.
               CHUNK_OVERLAP characters are carried over to the next chunk
               for continuity across chunk boundaries.

        Sentence-aware splitting is preferred over character slicing because
        it never cuts mid-sentence, preserving grammatical units that
        embedding models tokenise reliably.

        Args:
            text        (str): Text to split.
            target_size (int): Target character count per chunk.

        Returns:
            list[str]: Text chunks, each approximately target_size characters.
        """
        if not text.strip():
            return []

        sentences = [s.strip() for s in _SENTENCE_BOUNDARY.split(text) if s.strip()]
        if not sentences:
            return [text.strip()] if text.strip() else []

        chunks: list[str] = []
        buffer: list[str] = []
        buffer_len = 0

        for sentence in sentences:
            sentence_len = len(sentence) + 1
            if buffer_len + sentence_len > target_size and buffer:
                chunk_text = " ".join(buffer).strip()
                if chunk_text:
                    chunks.append(chunk_text)
                # Overlap: keep last CHUNK_OVERLAP chars worth of sentences
                overlap_buffer: list[str] = []
                overlap_len = 0
                for s in reversed(buffer):
                    if overlap_len + len(s) <= settings.CHUNK_OVERLAP:
                        overlap_buffer.insert(0, s)
                        overlap_len += len(s) + 1
                    else:
                        break
                buffer = overlap_buffer
                buffer_len = overlap_len

            buffer.append(sentence)
            buffer_len += sentence_len

        # Flush remaining buffer
        if buffer:
            chunk_text = " ".join(buffer).strip()
            if chunk_text:
                chunks.append(chunk_text)

        return chunks
