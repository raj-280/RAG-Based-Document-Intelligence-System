"""
settings.py — Centralised application configuration.

All values are loaded from the .env file at startup using pydantic-settings.
This single source-of-truth approach means every module imports `settings`
instead of calling os.getenv() individually, keeping config changes in one place.

Design decisions documented inline with WHY each value was chosen.
"""

from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field


class Settings(BaseSettings):
    """
    Application settings loaded from environment variables / .env file.

    Uses pydantic-settings so every field is type-validated at startup.
    Any missing required key (API keys) raises a clear ValidationError instead
    of a cryptic KeyError deep in the call stack.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",  # silently ignore unknown env vars
    )

    # ── API Keys ────────────────────────────────────────────────────────────
    GROQ_API_KEY: str = Field(default="", description="Groq API key")
    GEMINI_API_KEY: str = Field(default="", description="Google Gemini API key")
    PINECONE_API_KEY: str = Field(default="", description="Pinecone API key")

    # ── LLM Configuration ───────────────────────────────────────────────────
    GROQ_MODEL: str = Field(
        default="llama-3.1-8b-instant",
        description=(
            "Primary LLM. LLaMA 3.1 8B via Groq is chosen because: "
            "(1) free tier gives 500k tokens/day, "
            "(2) 128k context window fits large retrieved chunks, "
            "(3) Groq's LPU inference is ~300 tok/s — near-instant responses, "
            "(4) 8B param model is strong enough for RAG answer synthesis."
        ),
    )
    GEMINI_MODEL: str = Field(
        default="gemini-2.5-pro",
        description=(
            "Fallback LLM when Groq quota is exhausted. "
            "gemini-2.0-flash works with the new google-genai SDK."
        ),
    )

    # ── Pinecone Vector Store ───────────────────────────────────────────────
    PINECONE_INDEX: str = Field(
        default="rag-index",
        description="Name of the Pinecone index to create/use.",
    )
    PINECONE_DIMENSION: int = Field(
        default=768,
        description=(
            "Vector dimensionality — MUST match the embedding model output. "
            "BGE-base-en-v1.5 outputs 768-dim vectors."
        ),
    )
    PINECONE_METRIC: str = Field(
        default="cosine",
        description="Distance metric. Cosine similarity works well for sentence embeddings.",
    )

    # ── Embedding Model ─────────────────────────────────────────────────────
    EMBEDDING_MODEL: str = Field(
        default="BAAI/bge-base-en-v1.5",
        description=(
            "Dense embedding model. BGE-base-en-v1.5 is chosen because: "
            "(1) top MTEB leaderboard score among small models, "
            "(2) 768-dim output — good quality/size trade-off, "
            "(3) ~110MB on disk — CPU-friendly, loads in <5s on 8GB RAM, "
            "(4) requires special query prefix (see EMBEDDING_QUERY_PREFIX)."
        ),
    )
    EMBEDDING_QUERY_PREFIX: str = Field(
        default="Represent this sentence for searching relevant passages: ",
        description=(
            "BGE models are asymmetrically trained: queries use this prefix, "
            "documents do NOT. Omitting it on queries degrades retrieval quality "
            "significantly. This is a BGE-specific requirement."
        ),
    )

    # ── Reranker Model ──────────────────────────────────────────────────────
    RERANKER_MODEL: str = Field(
        default="BAAI/bge-reranker-base",
        description=(
            "Cross-encoder reranker. BGE-reranker-base is chosen because: "
            "(1) cross-encoders attend jointly to query+passage — far more "
            "accurate than bi-encoders for final ranking, "
            "(2) base variant is ~280MB — runs comfortably on CPU, "
            "(3) free, local, no API quota. "
            "Used as the last step: rerank TOP_K_RRF → TOP_K_RERANK."
        ),
    )

    # ── Chunking Strategy ───────────────────────────────────────────────────
    CHUNK_SIZE_LARGE: int = Field(
        default=1000,
        description=(
            "Large chunk for context-rich passages (section summaries, "
            "dense technical paragraphs). Stored with metadata 'size=large'."
        ),
    )
    CHUNK_SIZE_MEDIUM: int = Field(
        default=400,
        description=(
            "Medium chunk — primary retrieval unit. Balances specificity "
            "and context. Most queries will be answered from medium chunks."
        ),
    )
    CHUNK_SIZE_SMALL: int = Field(
        default=150,
        description=(
            "Small chunk for precise fact retrieval (definitions, numbers, "
            "short answers). Helps when the answer is a single sentence."
        ),
    )
    CHUNK_OVERLAP: int = Field(
        default=50,
        description=(
            "Characters of overlap between adjacent chunks to avoid "
            "splitting mid-sentence and losing boundary context."
        ),
    )

    # ── Retrieval Parameters ────────────────────────────────────────────────
    TOP_K_DENSE: int = Field(
        default=20,
        description="How many top results to retrieve from Pinecone (dense ANN search).",
    )
    TOP_K_SPARSE: int = Field(
        default=20,
        description="How many top results to retrieve from BM25 (sparse keyword search).",
    )
    TOP_K_RRF: int = Field(
        default=10,
        description=(
            "How many chunks to keep after Reciprocal Rank Fusion merging "
            "dense + sparse results. Input to the reranker."
        ),
    )
    TOP_K_RERANK: int = Field(
        default=5,
        description=(
            "Final number of chunks fed to the LLM after cross-encoder reranking. "
            "5 is empirically good: enough context without hitting token limits."
        ),
    )
    RRF_K: int = Field(
        default=60,
        description=(
            "RRF constant k. Score = 1 / (k + rank). "
            "k=60 is the standard value from the original RRF paper (Cormack 2009). "
            "Higher k → less aggressive rank discounting."
        ),
    )

    # ── LLM Context ─────────────────────────────────────────────────────────
    MAX_CONTEXT_CHARS: int = Field(
        default=4000,
        description=(
            "Hard cap on total characters sent as context to the LLM. "
            "Prevents prompt bloat while fitting comfortably in Groq's context."
        ),
    )

    # ── Local Storage Paths ──────────────────────────────────────────────────
    BM25_INDEX_DIR: Path = Field(
        default=Path("data/bm25_index/"),
        description="Directory where serialised BM25 index files are stored.",
    )
    UPLOAD_DIR: Path = Field(
        default=Path("data/uploads/"),
        description="Temporary directory for uploaded files during ingestion.",
    )
    LOG_DIR: Path = Field(
        default=Path("logs/"),
        description="Directory for application log files.",
    )
    IMAGE_DIR: Path = Field(
        default=Path("data/images/"),
        description=(
            "Directory where extracted PDF images are saved as PNG files. "
            "Each image is saved as {image_id}.png and served by the "
            "GET /api/v1/image/{image_id} endpoint."
        ),
    )


# Module-level singleton — import this everywhere:
#   from config.settings import settings
settings = Settings()