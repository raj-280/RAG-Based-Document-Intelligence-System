"""
query.py — Query router.

POST /api/v1/query runs the full advanced RAG pipeline:
    query expansion → multi-embedding → hybrid retrieval (dense+sparse+RRF)
    → cross-encoder reranking → small-to-big L1 expansion → LLM generation.

RAGChain.query() returns a plain dict:
    {answer, sources, chunks_used, retrieval_method}
This router maps it to QueryResponse and logs timing per request.

The retrieval_method string returned from the chain describes the full
pipeline path, e.g.:
    "hybrid+rrf+rerank (queries=3, dense=8, sparse=5, both=3, merged=16, reranked→5)"
"""

import time

from fastapi import APIRouter, Depends, HTTPException

from api.dependencies import get_rag_chain
from api.schemas import QueryRequest, QueryResponse
from utils.logger import get_logger

logger = get_logger(__name__)

router = APIRouter(prefix="/api/v1", tags=["Query"])


@router.post(
    "/query",
    response_model=QueryResponse,
    summary="Query the full RAG pipeline",
    description=(
        "Runs: query expansion (LLM generates 2 alternatives) → "
        "multi-query hybrid retrieval (dense + BM25 + RRF) → "
        "cross-encoder reranking → small-to-big L1 context expansion → "
        "LLM answer generation. Supports multi-turn chat via chat_history."
    ),
)
async def query(
    request: QueryRequest,
    rag_chain=Depends(get_rag_chain),
) -> QueryResponse:
    """
    Run the advanced RAG pipeline for a user question.

    The full pipeline (query expansion + hybrid RRF + rerank + small-to-big)
    is entirely contained in rag_chain.query(). This handler validates input,
    calls the chain, logs timing, and maps the dict result to QueryResponse.

    Args:
        request  (QueryRequest): Validated body — question, top_k,
                                  filter_sources, chat_history.
        rag_chain               : Injected RAGChain singleton.

    Returns:
        QueryResponse: answer, sources, chunks_used, retrieval_method.

    Raises:
        HTTPException 400: Empty question.
        HTTPException 500: Pipeline error.
    """
    question = request.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    logger.info(
        "query: received='%s...' top_k=%d filter_sources=%s",
        question[:80],
        request.top_k,
        request.filter_sources,
    )

    t0 = time.perf_counter()

    try:
        result: dict = rag_chain.query(
            question=question,
            chat_history=request.chat_history,
            filter_sources=request.filter_sources,
        )
    except Exception as exc:
        elapsed = time.perf_counter() - t0
        logger.error(
            "query: pipeline error after %.2fs — %s", elapsed, exc, exc_info=True
        )
        raise HTTPException(status_code=500, detail=f"Query pipeline error: {exc}")

    elapsed = time.perf_counter() - t0
    logger.info(
        "query: answered in %.2fs. sources=%s method=%s",
        elapsed,
        result.get("sources", []),
        result.get("retrieval_method", ""),
    )

    # Slice chunks_used to honour the requested top_k
    # (rag_chain uses settings.TOP_K_RERANK internally; top_k from request
    #  is an additional UI-level trim for how many to show in the response)
    chunks = result.get("chunks_used", [])
    if request.top_k < len(chunks):
        chunks = chunks[: request.top_k]

    return QueryResponse(
        answer=result.get("answer", ""),
        sources=result.get("sources", []),
        chunks_used=chunks,
        retrieval_method=result.get("retrieval_method", ""),
    )
