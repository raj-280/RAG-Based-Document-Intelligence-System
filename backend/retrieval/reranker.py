"""
reranker.py — Cross-encoder reranking using BAAI/bge-reranker-base.

Technique: Cross-encoder (bi-directional attention over query+document pair).
    Unlike bi-encoders (where query and document are embedded independently),
    a cross-encoder receives the CONCATENATED [query, document] pair and runs
    full transformer self-attention over both simultaneously.

    This gives the cross-encoder access to every token-level interaction
    between query and document, enabling much finer-grained relevance
    judgment than dot product between independent embeddings.

    Cost: O(n) forward passes where n = number of candidates. This is why
    cross-encoders are used only on a small set of candidates (TOP_K_RRF ≤ 10),
    not the full corpus.

BGE-reranker-base:
    - ~280MB on disk, fully CPU-compatible.
    - SentenceTransformers CrossEncoder API provides a clean predict() method.
    - Outputs a raw scalar logit per pair (higher = more relevant).
    - max_length=512 tokens handles our largest chunks comfortably.

Fallback behaviour:
    If the cross-encoder raises any exception (OOM, model not loaded),
    the method returns the top_n candidates in their original RRF order.
    This ensures the pipeline never breaks even if reranking fails.
"""

from __future__ import annotations

from sentence_transformers import CrossEncoder  # type: ignore

from config.settings import settings
from utils.logger import get_logger

logger = get_logger(__name__)


class Reranker:
    """
    Cross-encoder reranker that scores (query, candidate) pairs.

    Loaded once at startup and reused for all requests.

    Usage:
        reranker = Reranker()
        ranked = reranker.rerank(
            query="what is the revenue?",
            candidates=[...],  # list of chunk dicts from HybridRetriever
            top_n=5,
        )

    Input:  query string + list of candidate chunk dicts.
    Output: list[dict] — top_n candidates sorted by cross-encoder score.
    """

    def __init__(self) -> None:
        """
        Load the BGE cross-encoder model onto CPU.

        CrossEncoder wraps a HuggingFace sequence-classification model.
        predict() calls forward() on all pairs and returns scalar logits.

        max_length=512: BGE-reranker-base's max input length in tokens.
        Our chunks are max 1000 characters ≈ 200-300 tokens — well within limit.
        """
        logger.info(
            "Reranker.__init__: loading cross-encoder '%s'...",
            settings.RERANKER_MODEL,
        )
        self._model = CrossEncoder(
            settings.RERANKER_MODEL,
            device="cpu",
            max_length=512,
        )
        logger.info("Reranker.__init__: cross-encoder loaded.")

    def rerank(
        self,
        query: str,
        candidates: list[dict],
        top_n: int | None = None,
    ) -> list[dict]:
        """
        Score all (query, candidate_text) pairs and return the top_n.

        Algorithm:
            1. Build pairs: [[query, c["text"]] for c in candidates].
            2. CrossEncoder.predict(pairs) returns numpy array of scores
               (one scalar per pair). Higher = more relevant.
            3. Attach 'rerank_score' to each candidate dict.
            4. Sort by rerank_score descending.
            5. Return top_n results.

        Fallback:
            If predict() raises any exception (e.g., OOM on very large batches),
            log the error and return candidates[:top_n] in their original order.
            This preserves RRF ranking rather than failing the whole request.

        Args:
            query      (str):        User query string.
            candidates (list[dict]): Chunk dicts from HybridRetriever.retrieve().
                                     Each must have a 'text' key.
            top_n      (int|None):   Number of results to return.
                                     Defaults to settings.TOP_K_RERANK.

        Returns:
            list[dict]: top_n candidates sorted by cross-encoder score (desc).
                        Each dict has an added 'rerank_score' (float) key.
        """
        top_n = top_n or settings.TOP_K_RERANK

        if not candidates:
            return []

        pairs = [[query, c.get("text", "")] for c in candidates]

        try:
            logger.debug(
                "Reranker.rerank: scoring %d pairs with '%s'...",
                len(pairs),
                settings.RERANKER_MODEL,
            )
            scores = self._model.predict(
                pairs,
                batch_size=min(32, len(pairs)),
                show_progress_bar=False,
            )

            # Attach scores and sort descending
            scored: list[dict] = []
            for candidate, score in zip(candidates, scores):
                entry = dict(candidate)
                entry["rerank_score"] = float(score)
                scored.append(entry)

            scored.sort(key=lambda x: x["rerank_score"], reverse=True)
            result = scored[:top_n]

            logger.info(
                "Reranker.rerank: %d candidates → top %d. "
                "Best=%.4f, Worst=%.4f",
                len(candidates),
                len(result),
                result[0]["rerank_score"] if result else 0,
                result[-1]["rerank_score"] if result else 0,
            )
            return result

        except Exception as exc:
            # Non-fatal fallback: return top_n in original RRF order
            logger.error(
                "Reranker.rerank: cross-encoder failed (%s). "
                "Falling back to RRF order for top %d.",
                exc,
                top_n,
            )
            fallback = [dict(c) for c in candidates[:top_n]]
            for c in fallback:
                c["rerank_score"] = c.get("rrf_score", 0.0)   # preserve RRF score
            return fallback
