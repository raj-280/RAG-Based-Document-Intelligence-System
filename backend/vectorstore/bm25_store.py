"""
bm25_store.py — BM25Okapi sparse keyword retrieval index.

Technique: BM25 (Best Match 25) — probabilistic term-frequency weighting.
    BM25Okapi is the standard ranking function used by Elasticsearch and Solr.
    It scores documents by term frequency (TF) and inverse document frequency
    (IDF), with length normalisation (parameter b=0.75).

    BM25 complements dense retrieval:
    - Dense: finds semantically similar text (paraphrases, synonyms).
    - Sparse: finds exact keyword matches ("invoice #12345", acronyms, codes).
    Hybrid retrieval using both consistently outperforms either alone.

    Robertson et al. (2009) "The Probabilistic Relevance Framework: BM25 and Beyond"
    is the canonical reference.

Tokenisation:
    Simple lowercase + punctuation removal + whitespace split. Chosen over
    NLTK/spaCy stemming for two reasons:
    (1) No extra runtime dependencies.
    (2) For technical documents, exact keywords (product codes, IDs) matter
        more than stemmed roots, so aggressive normalisation hurts recall.

Persistence:
    BM25Okapi and all chunk data are serialised with pickle after every
    ingest. On restart, load() restores them so BM25 search is available
    immediately without re-processing any documents.

Memory: BM25Okapi for 10k chunks ≈ 20-50MB in RAM — well within budget.
"""

from __future__ import annotations

import pickle
import re
import string
from pathlib import Path
from typing import Any

from config.settings import settings
from utils.logger import get_logger
from ingestion.chunker import Chunk

logger = get_logger(__name__)

# Pre-compiled punctuation removal regex for performance
_PUNCT_RE = re.compile(r"[" + re.escape(string.punctuation) + r"]")


class BM25Store:
    """
    BM25Okapi sparse keyword index over all ingested document chunks.

    The index is rebuilt from scratch whenever new chunks are added
    (BM25 IDF is a corpus-level statistic; incremental updates would
    require recomputing IDF for every affected term).

    State stored:
        _bm25           : BM25Okapi instance (the actual index).
        _chunks         : list[dict] — chunk metadata dicts (text + provenance).
        _chunk_ids      : list[str]  — chunk_id per position (parallel to _chunks).
        _tokenised_corpus : list[list[str]] — tokenised text per chunk.

    Public interface:
        build_index(chunks) → None
        search(query, top_k) → list[dict]
        save(path) → None
        load(path) → None
        preprocess(text) → list[str]
    """

    def __init__(self) -> None:
        """
        Initialise empty BM25 store state.
        """
        self._bm25: Any | None = None
        self._chunks: list[dict] = []
        self._chunk_ids: list[str] = []
        self._tokenised_corpus: list[list[str]] = []

    def build_index(self, chunks: list[Chunk]) -> None:
        """
        Build a BM25Okapi index from a list of Chunk objects.

        Steps:
            1. Convert each Chunk to a metadata dict (for retrieval output).
            2. Tokenise each chunk's text via preprocess().
            3. Instantiate BM25Okapi with the tokenised corpus.
               BM25Okapi computes IDF at construction time — O(n) operation.

        This method ADDS to the existing store (extends self._chunks).
        To replace the index completely, call it on all chunks at once.
        For incremental ingest, append new chunks and call rebuild_from_store().

        Args:
            chunks (list[Chunk]): Level 3 chunks to add to the index.
                                   These are the same chunks upserted to Pinecone.

        Returns:
            None
        """
        from rank_bm25 import BM25Okapi  # type: ignore

        if not chunks:
            logger.warning("BM25Store.build_index: called with empty chunk list")
            return

        new_dicts = [c.to_metadata() for c in chunks]
        new_ids = [c.chunk_id for c in chunks]
        new_tokens = [self.preprocess(c.text) for c in chunks]

        self._chunks.extend(new_dicts)
        self._chunk_ids.extend(new_ids)
        self._tokenised_corpus.extend(new_tokens)

        # Rebuild the full BM25 index (IDF must be recalculated for all terms)
        self._bm25 = BM25Okapi(self._tokenised_corpus)

        logger.info(
            "BM25Store.build_index: index rebuilt — %d total chunks "
            "(%d newly added)",
            len(self._chunks),
            len(new_dicts),
        )

    def search(self, query: str, top_k: int = 20) -> list[dict]:
        """
        Search the BM25 index for the top-k most relevant chunks.

        Process:
            1. Tokenise the query identically to how documents were tokenised.
            2. BM25Okapi.get_scores() returns a relevance score for every
               document in the corpus. This is O(|query_tokens| × |corpus|).
            3. Sort scores descending, take the top_k indices.
            4. Build result dicts from the corresponding chunk metadata.
            5. Exclude zero-score results (no keyword overlap at all).

        Args:
            query  (str): User query or expanded query string.
            top_k  (int): Number of results to return.

        Returns:
            list[dict]: Up to top_k results, each dict has:
                chunk_id, score, text, source, page_number, level, parent_id.
                Returns [] if the index is empty.
        """
        if self._bm25 is None or not self._chunks:
            logger.warning(
                "BM25Store.search: index is empty — call build_index() first"
            )
            return []

        import numpy as np

        tokens = self.preprocess(query)
        if not tokens:
            return []

        scores: np.ndarray = self._bm25.get_scores(tokens)
        top_indices = scores.argsort()[::-1][:top_k]

        results: list[dict] = []
        for idx in top_indices:
            score = float(scores[idx])
            if score <= 0:
                continue   # skip zero-match results
            chunk_meta = self._chunks[idx]
            results.append({
                "chunk_id":     self._chunk_ids[idx],
                "score":        score,
                "text":         chunk_meta.get("text", ""),
                "source":       chunk_meta.get("source", ""),
                "page_number":  chunk_meta.get("page_number", 0),
                "level":        chunk_meta.get("level", 3),
                "parent_id":    chunk_meta.get("parent_id", ""),
                "metadata":     chunk_meta,
                # Image chunk fields — empty string for normal text chunks
                "content_type": chunk_meta.get("content_type", ""),
                "image_id":     chunk_meta.get("image_id", ""),
                "image_path":   chunk_meta.get("image_path", ""),
            })

        logger.debug(
            "BM25Store.search: '%s...' → %d results (top_k=%d)",
            query[:60],
            len(results),
            top_k,
        )
        return results

    def save(self, path: Path) -> None:
        """
        Serialise the BM25 index and all chunk data to a pickle file.

        Stores: _bm25, _chunks, _chunk_ids, _tokenised_corpus.
        After a server restart, load() fully restores BM25 search without
        re-ingesting documents.

        Args:
            path (Path): File path for the pickle file
                          (e.g., data/bm25_index/bm25_store.pkl).

        Returns:
            None
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "bm25": self._bm25,
            "chunks": self._chunks,
            "chunk_ids": self._chunk_ids,
            "tokenised_corpus": self._tokenised_corpus,
        }
        with open(path, "wb") as fh:
            pickle.dump(payload, fh)
        logger.info(
            "BM25Store.save: saved %d chunks to '%s'", len(self._chunks), path
        )

    def load(self, path: Path) -> None:
        """
        Restore the BM25 index from a previously saved pickle file.

        Called once at server startup from RAGChain.__init__(). After this
        call, search() is fully operational for all previously ingested docs.

        Args:
            path (Path): Path to the pickle file created by save().

        Returns:
            None — silently no-ops if the file doesn't exist.
        """
        path = Path(path)
        if not path.exists():
            logger.info(
                "BM25Store.load: no file at '%s' — starting fresh", path
            )
            return
        try:
            with open(path, "rb") as fh:
                payload = pickle.load(fh)
            self._bm25 = payload.get("bm25")
            self._chunks = payload.get("chunks", [])
            self._chunk_ids = payload.get("chunk_ids", [])
            self._tokenised_corpus = payload.get("tokenised_corpus", [])
            logger.info(
                "BM25Store.load: restored %d chunks from '%s'",
                len(self._chunks),
                path,
            )
        except Exception as exc:
            logger.error(
                "BM25Store.load: failed to load '%s': %s — index reset",
                path,
                exc,
            )
            self._bm25 = None
            self._chunks = []
            self._chunk_ids = []
            self._tokenised_corpus = []

    def delete_by_source(self, filename: str) -> int:
        """
        Remove all chunks from a specific source file and rebuild the index.

        Args:
            filename (str): Source filename to remove.

        Returns:
            int: Number of chunks removed.
        """
        from rank_bm25 import BM25Okapi  # type: ignore

        before = len(self._chunks)

        # Rebuild all parallel lists filtering out the target source
        filtered = [
            (c, cid, tok)
            for c, cid, tok in zip(
                self._chunks, self._chunk_ids, self._tokenised_corpus
            )
            if c.get("source") != filename
        ]

        if filtered:
            self._chunks, self._chunk_ids, self._tokenised_corpus = map(list, zip(*filtered))
            self._bm25 = BM25Okapi(self._tokenised_corpus)
        else:
            self._chunks = []
            self._chunk_ids = []
            self._tokenised_corpus = []
            self._bm25 = None

        removed = before - len(self._chunks)
        logger.info(
            "BM25Store.delete_by_source: removed %d chunks for '%s'",
            removed,
            filename,
        )
        return removed

    @staticmethod
    def preprocess(text: str) -> list[str]:
        """
        Tokenise text for BM25 indexing and querying.

        Pipeline:
            1. Lowercase — BM25 is case-insensitive by design.
            2. Remove punctuation — BM25 term matching doesn't need it,
               and punctuation creates spurious unique terms.
            3. Split on whitespace.
            4. Filter out single-character tokens (noise).

        The same preprocessing is applied to both documents (at index time)
        and queries (at search time). Using different preprocessing for each
        would cause query terms to miss matching document terms.

        Args:
            text (str): Raw text string.

        Returns:
            list[str]: List of lowercase, punctuation-free tokens.
        """
        if not text:
            return []
        text = text.lower()
        text = _PUNCT_RE.sub(" ", text)
        tokens = text.split()
        return [t for t in tokens if len(t) > 1]