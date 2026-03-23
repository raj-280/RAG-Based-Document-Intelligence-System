"""
embedder.py — Dense vector embeddings using BAAI/bge-base-en-v1.5.

Technique: Bi-encoder dense retrieval.
    BGE (BAAI General Embedding) encodes text into fixed-size vectors in a
    shared semantic space. Documents and queries with similar meaning end up
    near each other in this space (measured by cosine similarity).

Model choice — BAAI/bge-base-en-v1.5:
    - Consistently top-ranked on MTEB (Massive Text Embedding Benchmark)
      among sub-200MB models.
    - 768-dimensional output: sufficient semantic richness without the
      memory/speed cost of larger models (1024-dim, etc.).
    - ~110MB on disk; loads in <5s on CPU; inference ~20ms/batch.
    - Asymmetric training: the model was fine-tuned with distinct
      query and document objectives, requiring different treatment:
        * Documents: NO prefix. Embed as-is.
        * Queries:   Prepend EMBEDDING_QUERY_PREFIX.
      This asymmetry measurably improves retrieval recall (BGE paper, 2023).

Normalisation:
    normalize_embeddings=True (L2 normalisation). When vectors are L2-normalised,
    cosine similarity equals dot product, which is faster to compute and is
    required by Pinecone's cosine metric to work correctly.

JSON compatibility:
    SentenceTransformer.encode() returns numpy arrays. We convert to Python
    lists so the results can be JSON-serialised (for API responses, logging,
    and Pinecone which expects list[float]).

Batch size = 16:
    On 8GB RAM with no GPU, batch_size=16 keeps peak memory usage below
    ~400MB during encoding while maintaining reasonable throughput.
    Larger batches risk OOM on long documents.
"""

from __future__ import annotations

import numpy as np
from sentence_transformers import SentenceTransformer  # type: ignore

from config.settings import settings
from utils.logger import get_logger

logger = get_logger(__name__)

_DOCUMENT_BATCH_SIZE = 16   # safe for 8GB RAM CPU inference


class Embedder:
    """
    Wraps BAAI/bge-base-en-v1.5 for document and query embedding.

    Handles the BGE query/document asymmetry:
        - encode_documents(): no prefix, batch_size=16.
        - encode_query():     prepends EMBEDDING_QUERY_PREFIX.

    Both methods return Python list[float] (not numpy) for JSON compatibility.

    Usage:
        embedder = Embedder()
        doc_vecs = embedder.encode_documents(["chunk text one", "chunk text two"])
        q_vec    = embedder.encode_query("what is the revenue?")
    """

    def __init__(self) -> None:
        """
        Load BGE-base model onto CPU.

        SentenceTransformer automatically downloads the model on first use
        and caches it in ~/.cache/huggingface/. Subsequent loads use the cache.

        device="cpu" is explicit — even if CUDA is available on the host,
        we stay on CPU to avoid allocating GPU memory unnecessarily.
        """
        logger.info("Embedder.__init__: loading '%s' on CPU...", settings.EMBEDDING_MODEL)
        self._model = SentenceTransformer(
            settings.EMBEDDING_MODEL,
            device="cpu",
        )
        self._dim: int = self._model.get_sentence_embedding_dimension()
        logger.info(
            "Embedder.__init__: ready. dimension=%d", self._dim
        )

    @property
    def dimension(self) -> int:
        """
        Embedding vector dimensionality (768 for BGE-base-en-v1.5).

        Returns:
            int: Output vector length.
        """
        return self._dim

    def encode_documents(self, texts: list[str]) -> list[list[float]]:
        """
        Embed a list of document text chunks WITHOUT any query prefix.

        Called during ingestion to embed all Level 3 chunks before upsert
        to Pinecone and BM25 index building.

        BGE rule: document text is embedded exactly as-is. The query prefix
        is ONLY applied to queries (see encode_query). Mixing them up
        degrades retrieval quality.

        Args:
            texts (list[str]): List of chunk text strings. Can be empty.

        Returns:
            list[list[float]]: L2-normalised 768-dim vectors, one per input text.
                               Empty list if input is empty.
        """
        if not texts:
            return []

        logger.debug("Embedder.encode_documents: encoding %d texts...", len(texts))
        embeddings: np.ndarray = self._model.encode(
            texts,
            batch_size=_DOCUMENT_BATCH_SIZE,
            normalize_embeddings=True,      # L2-normalise for cosine metric
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        logger.debug(
            "Embedder.encode_documents: done. shape=%s", embeddings.shape
        )
        # Convert numpy array to Python list[list[float]] for JSON compatibility
        return embeddings.tolist()

    def encode_query(self, query: str) -> list[float]:
        """
        Embed a single query string WITH the BGE query prefix.

        BGE rule: queries MUST be prefixed with:
            "Represent this sentence for searching relevant passages: "
        This prefix was part of the BGE training setup and significantly
        improves asymmetric retrieval — the model learned to map prefixed
        queries close to relevant unprefixed documents.

        Args:
            query (str): Raw user question or search string.

        Returns:
            list[float]: L2-normalised 768-dim vector as Python list.
        """
        prefixed = settings.EMBEDDING_QUERY_PREFIX + query
        logger.debug(
            "Embedder.encode_query: encoding query (len=%d with prefix)", len(prefixed)
        )
        embedding: np.ndarray = self._model.encode(
            [prefixed],
            batch_size=1,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return embedding[0].tolist()
