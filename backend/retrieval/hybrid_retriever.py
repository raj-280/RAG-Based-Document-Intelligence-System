"""
hybrid_retriever.py — Hybrid search with Reciprocal Rank Fusion (RRF).

Technique: Hybrid Retrieval + RRF.
    Two complementary retrieval signals are fused without needing to normalise
    their scores to a common scale:

    Dense retrieval (Pinecone):
        Finds semantically similar text. Embedding-based cosine similarity
        excels at paraphrases and conceptual matches ("annual revenue" ≈
        "yearly earnings"). Can miss exact keyword matches.

    Sparse retrieval (BM25):
        Finds documents with high term overlap. Keyword search excels at
        exact matches (product codes, names, technical terms). Can miss
        paraphrases.

    RRF (Reciprocal Rank Fusion — Cormack, Clarke & Buettcher, 2009):
        Merges two ranked lists without score normalisation:
            RRF_score(d) = Σ_list  1 / (RRF_K + rank_in_list(d))
        Documents appearing in both lists accumulate score from each,
        rewarding cross-list agreement. k=60 is the canonical constant.

    Tagged output:
        Each result gets source="dense", "sparse", or "both" to allow
        downstream debugging and analysis of retrieval behaviour.

Source filtering:
    filter_sources restricts Pinecone search via metadata filter.
    BM25 doesn't have native filtering, so we apply it post-search.
"""

from __future__ import annotations

from collections import defaultdict

from config.settings import settings
from utils.logger import get_logger

logger = get_logger(__name__)


class HybridRetriever:
    """
    Fuses dense (Pinecone) and sparse (BM25) retrieval via RRF.

    Dependencies injected at construction time so they can be shared
    singletons managed by the dependency injector.

    Usage:
        retriever = HybridRetriever(pinecone_store, bm25_store)
        results = retriever.retrieve(
            query="revenue forecast",
            query_embedding=embedder.encode_query("revenue forecast"),
            filter_sources=["annual_report.pdf"],
        )

    Input:  query string + pre-computed query embedding + optional filter.
    Output: list[dict] — top TOP_K_RRF results with rrf_score and source tag.
    """

    def __init__(self, pinecone_store, bm25_store) -> None:
        """
        Wire the retriever with its store dependencies.

        Args:
            pinecone_store : PineconeStore instance (dense ANN).
            bm25_store     : BM25Store instance (sparse keyword).
        """
        self._pinecone = pinecone_store
        self._bm25 = bm25_store

    def retrieve(
        self,
        query: str,
        query_embedding: list[float],
        filter_sources: list[str] | None = None,
        top_k_dense: int | None = None,
        top_k_sparse: int | None = None,
        top_k_rrf: int | None = None,
    ) -> list[dict]:
        """
        Run hybrid retrieval and return RRF-fused results.

        Steps:
            1. Dense: Pinecone ANN search with pre-computed query embedding.
               Uses filter_sources as a metadata filter if provided.
            2. Sparse: BM25 keyword search on the query text.
               Applies filter_sources as post-search filtering.
            3. RRF fusion: merge both ranked lists into a single ranking.
            4. Tag each result: "dense", "sparse", or "both".
            5. Return the top top_k_rrf results.

        Args:
            query           (str):           User query text (for BM25).
            query_embedding (list[float]):   768-dim vector (for Pinecone).
            filter_sources  (list[str]|None): Restrict to these filenames.
            top_k_dense     (int|None):       Override for Pinecone K.
            top_k_sparse    (int|None):       Override for BM25 K.
            top_k_rrf       (int|None):       Override for output K.

        Returns:
            list[dict]: Fused and ranked results. Each dict has:
                chunk_id, text, source (filename), page_number, level, parent_id,
                rrf_score, retrieval_source ("dense"/"sparse"/"both").
        """
        top_k_dense = top_k_dense or settings.TOP_K_DENSE
        top_k_sparse = top_k_sparse or settings.TOP_K_SPARSE
        top_k_rrf = top_k_rrf or settings.TOP_K_RRF

        # ── Step 1: Dense retrieval ──────────────────────────────────
        dense_filter = None
        if filter_sources:
            dense_filter = {"source": {"$in": filter_sources}}

        dense_results = self._pinecone.query(
            embedding=query_embedding,
            top_k=top_k_dense,
            filter_dict=dense_filter,
        )
        logger.debug(
            "HybridRetriever.retrieve: dense=%d results", len(dense_results)
        )

        # ── Step 2: Sparse retrieval ─────────────────────────────────
        sparse_results = self._bm25.search(query, top_k=top_k_sparse)

        # Apply source filter to BM25 results (BM25 has no native filter)
        if filter_sources:
            sparse_results = [
                r for r in sparse_results
                if r.get("source") in filter_sources
            ]
        logger.debug(
            "HybridRetriever.retrieve: sparse=%d results (after filter)",
            len(sparse_results),
        )

        # ── Step 3: RRF fusion ───────────────────────────────────────
        fused = self._rrf_fusion(dense_results, sparse_results)

        # ── Step 4: Return top_k_rrf ─────────────────────────────────
        output = fused[:top_k_rrf]
        logger.info(
            "HybridRetriever.retrieve: query='%s...' → %d RRF results "
            "(dense=%d, sparse=%d, both=%d)",
            query[:60],
            len(output),
            sum(1 for r in output if r["retrieval_source"] == "dense"),
            sum(1 for r in output if r["retrieval_source"] == "sparse"),
            sum(1 for r in output if r["retrieval_source"] == "both"),
        )
        return output

    # ── Private helpers ───────────────────────────────────────────────

    @staticmethod
    def _rrf_fusion(
        dense_results: list[dict],
        sparse_results: list[dict],
        k: int | None = None,
    ) -> list[dict]:
        """
        Merge two ranked result lists using Reciprocal Rank Fusion.

        Formula (Cormack et al., 2009):
            RRF(d) = Σ_r  1 / (k + rank_r(d))

            where rank_r(d) is the 1-based position of document d in ranked
            list r. k=60 is the standard constant — higher k makes rank
            differences matter less (flatter weighting).

        Documents appearing in both lists get two additive contributions,
        rewarding cross-system agreement. Documents in only one list still
        get a score proportional to their rank in that list.

        Args:
            dense_results  (list[dict]): Ranked by cosine similarity (Pinecone).
            sparse_results (list[dict]): Ranked by BM25 score.
            k              (int|None):   RRF constant. Defaults to settings.RRF_K.

        Returns:
            list[dict]: All unique results sorted by RRF score descending.
                        Each result gets 'rrf_score' and 'retrieval_source'.
        """
        k = k or settings.RRF_K
        rrf_scores: dict[str, float] = defaultdict(float)
        result_data: dict[str, dict] = {}
        in_dense: set[str] = set()
        in_sparse: set[str] = set()

        # Accumulate RRF scores from dense list
        for rank, result in enumerate(dense_results, start=1):
            cid = result.get("chunk_id", "")
            if not cid:
                continue
            # RRF formula: score += 1 / (k + rank)
            rrf_scores[cid] += 1.0 / (k + rank)
            if cid not in result_data:
                result_data[cid] = result
            in_dense.add(cid)

        # Accumulate RRF scores from sparse list
        for rank, result in enumerate(sparse_results, start=1):
            cid = result.get("chunk_id", "")
            if not cid:
                continue
            rrf_scores[cid] += 1.0 / (k + rank)
            if cid not in result_data:
                result_data[cid] = result
            in_sparse.add(cid)

        # Build sorted output with source tags
        fused: list[dict] = []
        for cid in sorted(rrf_scores, key=lambda c: rrf_scores[c], reverse=True):
            entry = dict(result_data[cid])
            entry["rrf_score"] = round(rrf_scores[cid], 6)
            if cid in in_dense and cid in in_sparse:
                entry["retrieval_source"] = "both"
            elif cid in in_dense:
                entry["retrieval_source"] = "dense"
            else:
                entry["retrieval_source"] = "sparse"
            fused.append(entry)

        return fused
