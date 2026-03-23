"""
health.py — Health check router.

GET /api/v1/health checks all critical subsystems:
    1. Models loaded — embedder + reranker are in memory.
    2. Pinecone connected — index is reachable via describe_index_stats().
    3. API keys configured — presence check (not a live API call).

Components are accessed from the RAGChain singleton via sub-component
accessors in dependencies.py — no separate model loading here.

Returns HTTP 200 for both "healthy" and "degraded" so uptime monitors
don't mark the service down during partial failures. The 'status' field
carries the semantic health state.
"""

from fastapi import APIRouter, Depends

from api.dependencies import get_rag_chain, get_pinecone_store, get_embedder, get_reranker
from api.schemas import HealthResponse
from config.settings import settings
from utils.logger import get_logger

logger = get_logger(__name__)

router = APIRouter(prefix="/api/v1", tags=["Health"])


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="System health check",
    description=(
        "Checks that embedding models, cross-encoder reranker, and Pinecone "
        "are all operational. Returns 'healthy' only if all three pass."
    ),
)
async def health_check(
    rag_chain=Depends(get_rag_chain),
) -> HealthResponse:
    """
    Verify all RAG pipeline components are operational.

    Why accept rag_chain as a dependency?
        Injecting the chain via Depends() ensures all models are loaded
        (startup warm-up) before the health check runs. If init failed,
        the dependency resolution itself raises an error — which surfaces
        a clear startup failure rather than a misleading health pass.

    Args:
        rag_chain: Injected RAGChain singleton (triggers startup if cold).

    Returns:
        HealthResponse: Component status flags + overall status string.
    """
    # ── Check models loaded ──────────────────────────────────────────
    models_loaded = False
    try:
        embedder = get_embedder()
        reranker = get_reranker()
        models_loaded = (
            hasattr(embedder, "_model") and embedder._model is not None
            and hasattr(reranker, "_model") and reranker._model is not None
        )
    except Exception as exc:
        logger.warning("health_check: model check failed: %s", exc)

    # ── Check Pinecone connectivity ──────────────────────────────────
    pinecone_connected = False
    try:
        pinecone_connected = get_pinecone_store().is_connected()
    except Exception as exc:
        logger.warning("health_check: Pinecone check failed: %s", exc)

    groq_configured = bool(settings.GROQ_API_KEY)
    gemini_configured = bool(settings.GEMINI_API_KEY)

    all_ok = models_loaded and pinecone_connected and groq_configured
    status = "healthy" if all_ok else "degraded"

    logger.info(
        "health_check: status=%s models=%s pinecone=%s groq=%s gemini=%s",
        status, models_loaded, pinecone_connected, groq_configured, gemini_configured,
    )

    return HealthResponse(
        status=status,
        models_loaded=models_loaded,
        pinecone_connected=pinecone_connected,
        groq_configured=groq_configured,
        gemini_configured=gemini_configured,
    )
