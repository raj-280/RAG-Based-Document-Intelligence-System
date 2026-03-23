"""
schemas.py — Pydantic v2 request and response models for all API endpoints.

Why Pydantic v2?
    - Runtime type validation with clear error messages on bad input.
    - Automatic OpenAPI schema generation (visible at /docs).
    - model_config allows fine-grained serialisation control.
    - v2 is 5-50× faster than v1 at validation thanks to Rust core (pydantic-core).

All response models inherit from BaseModel so FastAPI can serialise them
directly to JSON without manual dict construction.
"""

from __future__ import annotations

from pydantic import BaseModel, Field


# ── Ingestion ──────────────────────────────────────────────────────────────────

class IngestResponse(BaseModel):
    """
    Response for POST /api/v1/ingest.

    Returned after a document is processed and indexed.

    Attributes:
        status        : "success" or "error".
        filename      : Name of the file that was ingested.
        chunks_created: Total chunk count added across all granularities.
        message       : Human-readable description of the outcome.
    """

    status: str = Field(..., examples=["success", "error"])
    filename: str = Field(..., examples=["annual_report.pdf"])
    chunks_created: int = Field(..., ge=0, examples=[87])
    message: str = Field(..., examples=["Successfully ingested 'annual_report.pdf' with 87 chunks."])


# ── Query ──────────────────────────────────────────────────────────────────────

class QueryRequest(BaseModel):
    """
    Request body for POST /api/v1/query.

    Attributes:
        question      : The user's natural language question.
        top_k         : Number of chunks to pass to the LLM after reranking.
                         Range [1, 20]; default 5.
        filter_sources: If provided, only search within these filenames.
                         Useful for "ask this document" UX patterns.
        chat_history  : Prior conversation turns for multi-turn QA.
                         Each dict must have "role" ("user"/"assistant")
                         and "content" (str).
    """

    question: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        examples=["What are the key risks mentioned in the report?"],
    )
    top_k: int = Field(
        default=5,
        ge=1,
        le=20,
        description="Number of reranked chunks to use as LLM context.",
    )
    filter_sources: list[str] | None = Field(
        default=None,
        examples=[["annual_report.pdf", "q3_results.xlsx"]],
        description="Restrict retrieval to specific filenames. None = search all.",
    )
    chat_history: list[dict] = Field(
        default_factory=list,
        description='[{"role": "user"/"assistant", "content": "..."}]',
    )


class QueryResponse(BaseModel):
    """
    Response for POST /api/v1/query.

    Attributes:
        answer          : The LLM-generated answer grounded in retrieved context.
        sources         : Unique filenames of documents used to answer.
        chunks_used     : The actual chunk dicts passed to the LLM. Useful for
                          frontend citation rendering and debugging.
        retrieval_method: Description of the retrieval path (dense/sparse/rrf counts).
    """

    answer: str = Field(..., description="LLM-generated answer.")
    sources: list[str] = Field(default_factory=list, description="Source filenames cited.")
    chunks_used: list[dict] = Field(
        default_factory=list,
        description="Reranked chunks used as context. Each has: text, source, size, rerank_score.",
    )
    retrieval_method: str = Field(
        ...,
        description="Describes retrieval pipeline used (dense/sparse counts, RRF, reranking).",
        examples=["hybrid_rrf (dense=12, sparse=8, rrf=10, reranked→5)"],
    )
    answer_source: str = Field(
        default="document",
        description=(
            "Where the answer came from: "
            "'document' = answered from uploaded documents, "
            "'general' = answered from general knowledge (not in documents), "
            "'conversational' = greeting or casual message."
        ),
        examples=["document", "general", "conversational"],
    )


# ── Health ─────────────────────────────────────────────────────────────────────

class HealthResponse(BaseModel):
    """
    Response for GET /api/v1/health.

    Attributes:
        status          : "healthy" if all systems OK; "degraded" if some fail.
        models_loaded   : True when embedding + reranker models are in memory.
        pinecone_connected: True when Pinecone index is reachable.
        groq_configured : True when GROQ_API_KEY is set (not validated against API).
        gemini_configured: True when GEMINI_API_KEY is set.
    """

    status: str = Field(..., examples=["healthy", "degraded"])
    models_loaded: bool = Field(..., description="Embedder + reranker loaded into memory.")
    pinecone_connected: bool = Field(..., description="Pinecone index reachable.")
    groq_configured: bool = Field(..., description="Groq API key is set.")
    gemini_configured: bool = Field(..., description="Gemini API key is set.")


# ── Documents ──────────────────────────────────────────────────────────────────

class DeleteResponse(BaseModel):
    """
    Response for DELETE /api/v1/document/{filename}.

    Attributes:
        status  : "success" or "error".
        filename: The file that was deleted.
        message : Human-readable result description.
    """

    status: str = Field(..., examples=["success"])
    filename: str = Field(..., examples=["report.pdf"])
    message: str = Field(
        ...,
        examples=["Deleted 'report.pdf' — removed from vector store and BM25 index."],
    )


class DocumentsResponse(BaseModel):
    """
    Response for GET /api/v1/documents.

    Attributes:
        documents: List of filenames currently indexed in the vector store.
        count    : Number of documents (convenience field for frontend).
    """

    documents: list[str] = Field(
        default_factory=list,
        description="Filenames of all ingested documents.",
        examples=[["annual_report.pdf", "q3_results.xlsx"]],
    )
    count: int = Field(..., ge=0, description="Number of indexed documents.")
