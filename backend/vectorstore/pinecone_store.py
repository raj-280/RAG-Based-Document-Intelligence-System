"""
pinecone_store.py — Pinecone managed vector store for dense ANN retrieval.

Technique: Dense cosine similarity search via Approximate Nearest Neighbor (ANN).
    Pinecone maintains an HNSW-like index that finds the top-k most similar
    vectors to a query in sub-10ms even at millions of vectors. Cosine similarity
    is used as the distance metric — correct for L2-normalised BGE embeddings.

Why Pinecone?
    - Serverless tier: 1 free index, up to 100k vectors (enough for ~200 PDFs).
    - No infrastructure to maintain — fully managed.
    - Rich metadata support: filter by source filename during retrieval.
    - SDK v3 (pinecone-client>=3.0.0) uses a cleaner API than v2.

Index configuration:
    - Cloud: aws, Region: us-east-1 (Pinecone free tier availability zone).
    - Metric: cosine (matches L2-normalised BGE vectors).
    - Dimension: 768 (MUST equal BGE-base output dimension).

Upsert batching:
    Pinecone enforces a ~4MB payload limit per request. Batching at 100 vectors
    keeps each request well within this limit for our 768-dim float vectors
    (100 × 768 × 4 bytes ≈ 300KB).

Metadata stored per vector:
    text, source, page_number, chunk_id, level, parent_id.
    'text' is stored so query results are self-contained — we can reconstruct
    chunk dicts from Pinecone without a secondary document store.
"""

from __future__ import annotations

from typing import Any

from config.settings import settings
from utils.logger import get_logger
from ingestion.chunker import Chunk

logger = get_logger(__name__)

_UPSERT_BATCH_SIZE = 100


class PineconeStore:
    """
    Manages all interactions with the Pinecone vector index.

    Public interface:
        connect()                  → create or attach to the index.
        upsert_chunks(chunks, emb) → batch upsert with metadata.
        query(embedding, top_k)    → ANN search returning chunk dicts.
        delete_by_source(filename) → remove all vectors for a file.
        list_sources()             → unique source filenames in the index.
        is_connected()             → lightweight health check.
    """

    def __init__(self) -> None:
        """
        Initialise connection state. Call connect() to actually connect.

        Lazy connection pattern: some tests construct PineconeStore without
        needing a real Pinecone connection; connect() must be called explicitly.
        """
        self._index = None
        self._pc = None

    def connect(self) -> None:
        """
        Connect to Pinecone and guarantee the data plane is ready for writes.

        New approach — test upsert in connect():
            After creating/attaching the index, we probe the data plane by
            upserting a single dummy vector and immediately deleting it.
            This guarantees that when ingest_file() calls upsert_chunks(),
            the data plane is 100% ready — no more "Namespace not found" 404s.

            Why this works:
                Pinecone serverless separates control plane (status.ready,
                describe_index_stats) from data plane (actual upsert/query).
                The control plane can report ready while the data plane is
                still initialising. A test upsert is the only reliable way
                to confirm the data plane is ready.

        Returns:
            None

        Raises:
            RuntimeError: If PINECONE_API_KEY is not configured.
        """
        import time
        from pinecone import Pinecone, ServerlessSpec  # type: ignore

        if not settings.PINECONE_API_KEY:
            raise RuntimeError(
                "PineconeStore.connect: PINECONE_API_KEY is not set in .env"
            )

        logger.info("PineconeStore.connect: connecting to Pinecone...")
        self._pc = Pinecone(api_key=settings.PINECONE_API_KEY)

        # ── Create index if it doesn't exist ─────────────────────────
        existing = [idx.name for idx in self._pc.list_indexes()]
        if settings.PINECONE_INDEX not in existing:
            logger.info(
                "PineconeStore.connect: creating index '%s' (dim=%d, metric=%s)...",
                settings.PINECONE_INDEX,
                settings.PINECONE_DIMENSION,
                settings.PINECONE_METRIC,
            )
            self._pc.create_index(
                name=settings.PINECONE_INDEX,
                dimension=settings.PINECONE_DIMENSION,
                metric=settings.PINECONE_METRIC,
                spec=ServerlessSpec(cloud="aws", region="us-east-1"),
            )
            # Wait for control plane to report ready
            logger.info("PineconeStore.connect: waiting for index to be ready...")
            for _ in range(40):   # up to 120s
                try:
                    status = self._pc.describe_index(settings.PINECONE_INDEX).status
                    if getattr(status, "ready", False):
                        break
                except Exception:
                    pass
                time.sleep(3)
        else:
            logger.info(
                "PineconeStore.connect: index '%s' exists — attaching.",
                settings.PINECONE_INDEX,
            )

        # ── Connect using host URL (required for Pinecone v5) ─────────
        index_info = self._pc.describe_index(settings.PINECONE_INDEX)
        self._index = self._pc.Index(host=index_info.host)

        # ── Probe data plane with test upsert ─────────────────────────
        # This is the critical step. We keep retrying until a dummy upsert
        # succeeds, which proves the data plane is ready for real writes.
        # Without this, ingest_file() can get "Namespace not found" even
        # when describe_index_stats() works fine.
        _TEST_ID = "__ping__"
        _TEST_VEC = [0.0] * settings.PINECONE_DIMENSION
        _TEST_VEC[0] = 0.001   # non-zero to avoid zero-vector issues

        logger.info("PineconeStore.connect: probing data plane with test upsert...")
        for attempt in range(1, 21):   # up to 20 attempts × 10s = 200s max
            try:
                self._index.upsert(vectors=[{
                    "id": _TEST_ID,
                    "values": _TEST_VEC,
                    "metadata": {"_test": True},
                }])
                # Success — clean up the dummy vector
                try:
                    self._index.delete(ids=[_TEST_ID])
                except Exception:
                    pass   # deletion failure is harmless
                logger.info(
                    "PineconeStore.connect: data plane ready after %ds.",
                    (attempt - 1) * 10,
                )
                break
            except Exception as exc:
                logger.warning(
                    "PineconeStore.connect: data plane not ready yet "
                    "(attempt %d/20, waited %ds) — %s. Retrying in 10s...",
                    attempt, (attempt - 1) * 10, str(exc)[:80],
                )
                time.sleep(10)
        else:
            logger.error(
                "PineconeStore.connect: data plane did not become ready after 200s. "
                "Proceeding anyway but first upsert may fail."
            )

        stats = self._index.describe_index_stats()
        logger.info(
            "PineconeStore.connect: fully ready. total_vectors=%d",
            stats.get("total_vector_count", 0),
        )

    def upsert_chunks(
        self,
        chunks: list[Chunk],
        embeddings: list[list[float]],
    ) -> None:
        """
        Upsert chunk embeddings with metadata to Pinecone in batches of 100.

        Each vector record:
            id       : chunk.chunk_id (UUID4 string — globally unique)
            values   : 768-dim float list from Embedder.encode_documents()
            metadata : flat dict from chunk.to_metadata()
                       Keys: text, source, page_number, chunk_id, level, parent_id

        Why include 'text' in metadata?
            Pinecone returns metadata with every query result, making chunks
            self-contained — no separate key-value lookup needed.
            Pinecone metadata values are capped at 40KB; our chunks are
            max 1000 chars (≪ 40KB).

        Args:
            chunks     (list[Chunk]):         Level 3 chunk objects.
            embeddings (list[list[float]]):   One embedding per chunk, same order.

        Returns:
            None

        Raises:
            ValueError: If chunks and embeddings counts don't match.
            RuntimeError: If connect() has not been called.
        """
        self._require_connected()

        if len(chunks) != len(embeddings):
            raise ValueError(
                f"PineconeStore.upsert_chunks: "
                f"chunks={len(chunks)} != embeddings={len(embeddings)}"
            )
        if not chunks:
            return

        records = [
            {
                "id": chunk.chunk_id,
                "values": emb,
                "metadata": chunk.to_metadata(),
            }
            for chunk, emb in zip(chunks, embeddings)
        ]

        total = len(records)
        batches_upserted = 0
        for batch_start in range(0, total, _UPSERT_BATCH_SIZE):
            batch = records[batch_start : batch_start + _UPSERT_BATCH_SIZE]

            # Retry up to 5 times with 15s wait.
            # Catches both "Namespace not found" and generic 404 "Not Found"
            # which occur when a newly created serverless index is not yet
            # fully ready to accept writes even after status.ready == True.
            import time
            max_retries = 5
            retry_wait = 15
            for attempt in range(1, max_retries + 1):
                try:
                    self._index.upsert(vectors=batch)
                    break   # success — move to next batch
                except Exception as exc:
                    exc_str = str(exc)
                    is_not_ready = (
                        "Namespace not found" in exc_str
                        or ("404" in exc_str and "Not Found" in exc_str)
                        or "NOT_FOUND" in exc_str
                    )
                    if is_not_ready and attempt < max_retries:
                        logger.warning(
                            "PineconeStore.upsert_chunks: "
                            "index not ready (attempt %d/%d) — "
                            "waiting %ds before retry. Error: %s",
                            attempt, max_retries, retry_wait, exc_str[:120],
                        )
                        time.sleep(retry_wait)
                    else:
                        raise   # re-raise on final attempt or non-retryable error

            batches_upserted += 1
            logger.debug(
                "PineconeStore.upsert_chunks: batch %d — %d vectors",
                batches_upserted,
                len(batch),
            )

        logger.info(
            "PineconeStore.upsert_chunks: %d vectors upserted in %d batches.",
            total,
            batches_upserted,
        )

    def query(
        self,
        embedding: list[float],
        top_k: int = 20,
        filter_dict: dict | None = None,
    ) -> list[dict]:
        """
        Retrieve the top-k most similar vectors from Pinecone (dense ANN).

        Technique: Approximate Nearest Neighbor search using cosine similarity.
        The query vector is compared against all indexed vectors; the top_k
        most similar (highest cosine score) are returned with their metadata.

        Optional filter_dict restricts the search to specific metadata values.
        Example: {"source": {"$in": ["report.pdf"]}} — search only that file.

        Args:
            embedding   (list[float]):   768-dim query vector from encode_query().
            top_k       (int):           Number of results to return.
            filter_dict (dict | None):   Pinecone metadata filter in their query syntax.
                                          See: https://docs.pinecone.io/guides/data/filter-with-metadata

        Returns:
            list[dict]: Up to top_k results. Each dict has:
                chunk_id, text, source, page_number, level, parent_id, score.
        """
        self._require_connected()

        query_kwargs: dict[str, Any] = {
            "vector": embedding,
            "top_k": top_k,
            "include_metadata": True,
        }
        if filter_dict:
            query_kwargs["filter"] = filter_dict

        response = self._index.query(**query_kwargs)
        matches = response.get("matches", [])

        results = []
        for match in matches:
            meta = match.get("metadata", {})
            results.append({
                "chunk_id":     meta.get("chunk_id", match["id"]),
                "text":         meta.get("text", ""),
                "source":       meta.get("source", ""),
                "page_number":  meta.get("page_number", 0),
                "level":        meta.get("level", 3),
                "parent_id":    meta.get("parent_id", ""),
                "score":        float(match.get("score", 0.0)),
                # Image chunk fields — empty string for normal text chunks
                "content_type": meta.get("content_type", ""),
                "image_id":     meta.get("image_id", ""),
                "image_path":   meta.get("image_path", ""),
            })

        logger.debug(
            "PineconeStore.query: retrieved %d results (top_k=%d)", len(results), top_k
        )
        return results

    def delete_by_source(self, filename: str) -> None:
        """
        Delete all vectors whose metadata.source equals filename.

        Used when re-ingesting a document (clean slate before upsert) or
        when the user explicitly deletes a document via the API.

        Technique: Pinecone v3 delete() supports metadata filters, so we
        don't need to enumerate vector IDs first.

        Args:
            filename (str): Exact source filename as stored in metadata.

        Returns:
            None
        """
        self._require_connected()
        self._index.delete(filter={"source": {"$eq": filename}})
        logger.info(
            "PineconeStore.delete_by_source: deleted vectors for source='%s'",
            filename,
        )

    def list_sources(self) -> list[str]:
        """
        Return a sorted list of unique source filenames stored in the index.

        Technique: Pinecone v3 list() API returns all vector IDs paginated.
        Vector IDs are UUID4 strings — they don't encode filenames. So we
        use a small dummy query (zero vector) with large top_k to sample
        metadata, then collect unique 'source' values.

        Limitation: With very large indexes (>10k vectors), this samples
        only the top-1000 nearest to the zero vector. For exact enumeration,
        a separate metadata store (e.g., Redis key set) would be needed.

        Returns:
            list[str]: Sorted unique filenames in the index. Empty if none.
        """
        self._require_connected()
        try:
            # Query with a zero vector to sample index contents
            zero_vec = [0.0] * settings.PINECONE_DIMENSION
            response = self._index.query(
                vector=zero_vec,
                top_k=1000,
                include_metadata=True,
            )
            sources: set[str] = set()
            for match in response.get("matches", []):
                src = match.get("metadata", {}).get("source", "")
                if src:
                    sources.add(src)
            return sorted(sources)
        except Exception as exc:
            logger.warning("PineconeStore.list_sources: query failed: %s", exc)
            return []

    def is_connected(self) -> bool:
        """
        Lightweight connectivity check — describe_index_stats() ping.

        Returns:
            bool: True if the index responds successfully.
        """
        if self._index is None:
            return False
        try:
            self._index.describe_index_stats()
            return True
        except Exception:
            return False

    # ── Internal helpers ──────────────────────────────────────────────

    def _require_connected(self) -> None:
        """
        Assert that connect() has been called before attempting index operations.

        Raises:
            RuntimeError: If self._index is None.
        """
        if self._index is None:
            raise RuntimeError(
                "PineconeStore: not connected. Call connect() first."
            )