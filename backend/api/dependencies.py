"""
dependencies.py — FastAPI dependency injection for all RAG components.

Architecture change from Prompt 1 → Prompt 2:
    The new generation/rag_chain.py RAGChain is SELF-ASSEMBLING — it
    instantiates every sub-component (Embedder, PineconeStore, BM25Store,
    HierarchicalChunker, HybridRetriever, Reranker, LLMClient, PromptBuilder)
    internally in its __init__().

    This simplifies the dependency graph significantly:
        Old: get_embedder() → get_reranker() → get_pinecone_store() → ...
             all manually composed in get_rag_chain().
        New: get_rag_chain() instantiates RAGChain() which does all of that.
             get_component() helpers extract sub-components FROM the chain
             for endpoints that need them directly (health check, document list).

Why @lru_cache(maxsize=1)?
    Models (BGE embedder ~110MB, BGE reranker ~280MB) must NOT be reloaded
    on every request. lru_cache makes each factory a process-level singleton:
    first call creates, subsequent calls return cached object instantly.

Why Depends() in routers?
    FastAPI resolves Depends() once per request and injects the singleton.
    Routers declare `chain = Depends(get_rag_chain)` and get the same
    object every time without any global variable.

Startup warm-up:
    main.py's lifespan calls get_rag_chain() explicitly before the server
    starts accepting requests. This triggers __init__() which loads models,
    connects Pinecone, and restores BM25 index — so the first real request
    is served with warm models.

Memory budget on 8GB RAM (no GPU):
    BGE embedder    ~110 MB
    BGE reranker    ~280 MB
    PyTorch + libs  ~300 MB
    BM25 index      ~50  MB (1k docs)
    FastAPI + OS    ~500 MB
    Total           ~1.24 GB  (leaves ~6.7 GB free)
"""

from __future__ import annotations

from functools import lru_cache

from utils.logger import get_logger

logger = get_logger(__name__)


@lru_cache(maxsize=1)
def get_rag_chain():
    """
    Create and cache the fully-assembled RAGChain singleton.

    The new generation.rag_chain.RAGChain self-assembles all sub-components
    in its __init__():
        DocumentProcessor, HierarchicalChunker, Embedder, PineconeStore,
        BM25Store, HybridRetriever, Reranker, LLMClient, PromptBuilder.

    On the very first call (startup lifespan event), this triggers:
        - BGE model downloads/loading from ~/.cache/huggingface/
        - Pinecone TCP connection + index creation if absent
        - BM25 pickle restore from data/bm25_index/bm25_store.pkl
        - Chunker store restore from data/bm25_index/chunker_stores.pkl

    Subsequent calls return the cached instance in O(1).

    Returns:
        RAGChain: The fully initialised full-pipeline singleton.
    """
    from generation.rag_chain import RAGChain

    logger.info("dependencies.get_rag_chain: initialising RAGChain (first call only)...")
    chain = RAGChain()
    logger.info("dependencies.get_rag_chain: RAGChain ready.")
    return chain


# ── Sub-component accessors ────────────────────────────────────────────────────
# Extract already-initialised components FROM the chain for specific endpoints.

def get_pinecone_store():
    """
    Return the PineconeStore from the cached RAGChain.

    Used by health check (connectivity ping), document listing (list_sources),
    and document deletion (delete_by_source).

    Returns:
        PineconeStore: Already-connected singleton.
    """
    return get_rag_chain().pinecone_store


def get_bm25_store():
    """
    Return the BM25Store from the cached RAGChain.

    Used by document deletion to keep BM25 and Pinecone in sync.

    Returns:
        BM25Store: Singleton keyword index, pre-loaded from disk.
    """
    return get_rag_chain().bm25_store


def get_embedder():
    """
    Return the Embedder from the cached RAGChain.

    Available for tests and future raw-embedding endpoints.

    Returns:
        Embedder: Singleton BGE-base embedding model.
    """
    return get_rag_chain().embedder


def get_reranker():
    """
    Return the Reranker from the cached RAGChain.

    Available for tests and future standalone reranking endpoints.

    Returns:
        Reranker: Singleton BGE-reranker-base CrossEncoder.
    """
    return get_rag_chain().reranker
