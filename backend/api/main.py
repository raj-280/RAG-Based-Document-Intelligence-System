"""
main.py — FastAPI application factory and entrypoint.

This module:
    1. Creates the FastAPI app instance with metadata.
    2. Adds CORSMiddleware (allows cross-origin requests from the Streamlit frontend).
    3. Adds a custom request logging middleware (method, path, status, duration).
    4. Registers all four routers: health, documents, ingest, query.
    5. Defines a lifespan context manager that:
        - Calls ensure_dirs() to create data/ and logs/ directories.
        - Calls get_rag_chain() to pre-load all ML models before serving traffic.
    6. Provides a root GET / endpoint as a quick liveness check.

Startup model warm-up rationale:
    If models were loaded lazily (on first request), the first user would
    experience a 15-30 second wait. By loading eagerly in the lifespan
    startup hook, all models are ready before the server begins accepting
    connections, giving every user a fast first response.

Run with:
    cd backend && uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
"""

import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware

from api.dependencies import get_rag_chain
from api.routers import health, documents, ingest, query, images
from utils.file_utils import ensure_dirs
from utils.logger import get_logger

logger = get_logger(__name__)


# ── Lifespan (startup / shutdown) ─────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    FastAPI lifespan context manager — runs startup code before serving,
    and shutdown code after the server stops.

    Startup:
        1. ensure_dirs()    — create data/uploads, data/bm25_index, logs/.
        2. get_rag_chain()  — cascade-load all models and connect to Pinecone.
           This triggers in order: BGE embedder → BGE reranker →
           Pinecone VectorStore → BM25Store (disk restore) →
           Retriever → LLMClient (Groq + Gemini).
           All results are cached by @lru_cache so subsequent calls are free.

    Shutdown:
        Nothing to clean up — ML models and Pinecone connections are
        released naturally when the process exits.

    Args:
        app (FastAPI): The application instance (not used directly).

    Yields:
        None — FastAPI handles the yield-based lifespan protocol.
    """
    # ── STARTUP ──────────────────────────────────────────────────────
    logger.info("lifespan: server starting up...")

    ensure_dirs()
    logger.info("lifespan: directories verified.")

    logger.info("lifespan: loading all models and connecting to stores...")
    startup_t0 = time.perf_counter()
    try:
        get_rag_chain()  # cascades through all @lru_cache factories
        elapsed = time.perf_counter() - startup_t0
        logger.info("lifespan: all models ready in %.1fs. Server is accepting requests.", elapsed)
    except Exception as exc:
        logger.error("lifespan: startup failed — %s", exc, exc_info=True)
        logger.warning(
            "lifespan: server will start but some endpoints may be unavailable. "
            "Check .env API keys and network connectivity."
        )

    yield   # ← server is running and handling requests

    # ── SHUTDOWN ─────────────────────────────────────────────────────
    logger.info("lifespan: server shutting down.")


# ── Application factory ───────────────────────────────────────────────────────

app = FastAPI(
    title="RAG API",
    description=(
        "Modular Retrieval-Augmented Generation API. "
        "Hybrid dense+sparse retrieval (Pinecone + BM25) with "
        "cross-encoder reranking (BGE) and Groq LLaMA 3.1 generation."
    ),
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)


# ── Middleware ────────────────────────────────────────────────────────────────

# CORS — allow the Streamlit frontend (port 8501) and any dev origin
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],           # restrict to specific origins in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def request_logging_middleware(request: Request, call_next) -> Response:
    """
    Log every HTTP request with method, path, status code, and duration.

    Why a middleware (not a route dependency)?
        Middleware wraps the entire request lifecycle including routing
        errors (404, 422 validation failures) which route-level dependencies
        would miss. This gives a complete audit trail of all traffic.

    Format:
        → POST /api/v1/ingest
        ← POST /api/v1/ingest  200  1.23s

    Args:
        request  (Request): Incoming HTTP request.
        call_next          : FastAPI's next-handler callable.

    Returns:
        Response: The response from downstream handler, unmodified.
    """
    t0 = time.perf_counter()
    logger.debug("→ %s %s", request.method, request.url.path)

    response = await call_next(request)

    elapsed = time.perf_counter() - t0
    logger.info(
        "← %s %s  %d  %.3fs",
        request.method,
        request.url.path,
        response.status_code,
        elapsed,
    )
    return response


# ── Routers ───────────────────────────────────────────────────────────────────

app.include_router(health.router)
app.include_router(documents.router)
app.include_router(ingest.router)
app.include_router(query.router)
app.include_router(images.router)


# ── Root endpoint ─────────────────────────────────────────────────────────────

@app.get("/", tags=["Root"], summary="API liveness check")
async def root() -> dict:
    """
    Minimal liveness endpoint — confirms the server process is running.

    Used by Docker healthchecks and as a quick sanity test after deployment.
    For a full health check (models + Pinecone), use GET /api/v1/health.

    Returns:
        dict: Static message with link to interactive API docs.
    """
    return {
        "message": "RAG API running",
        "docs": "/docs",
        "health": "/api/v1/health",
        "version": "1.0.0",
    }
