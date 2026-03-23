"""
documents.py — Document management router.

GET  /api/v1/documents              — list all ingested filenames
DELETE /api/v1/document/{filename}  — remove a document from all indexes

Both Pinecone (dense) and BM25 (sparse) must be cleaned together.
A document deleted from one but not the other would cause ghost results
in whichever search wasn't cleaned.

For DELETE, the BM25 store's save() is called after removal so the
cleaned state is persisted to disk before the response is returned.
"""

from fastapi import APIRouter, Depends, HTTPException

from api.dependencies import get_pinecone_store, get_bm25_store
from api.schemas import DocumentsResponse, DeleteResponse
from config.settings import settings
from utils.logger import get_logger

logger = get_logger(__name__)

router = APIRouter(prefix="/api/v1", tags=["Documents"])

_BM25_STORE_PATH = settings.BM25_INDEX_DIR / "bm25_store.pkl"


@router.get(
    "/documents",
    response_model=DocumentsResponse,
    summary="List all ingested documents",
    description="Returns filenames of every document currently indexed in the vector store.",
)
async def list_documents(
    vector_store=Depends(get_pinecone_store),
) -> DocumentsResponse:
    """
    List unique source filenames stored in Pinecone.

    Uses PineconeStore.list_sources() which samples metadata via a zero-vector
    query — returns unique 'source' field values across all indexed vectors.

    Args:
        vector_store: Injected PineconeStore singleton.

    Returns:
        DocumentsResponse: Sorted filenames + count.
    """
    try:
        sources = vector_store.list_sources()
        logger.info("list_documents: found %d documents", len(sources))
        return DocumentsResponse(documents=sources, count=len(sources))
    except Exception as exc:
        logger.error("list_documents: failed: %s", exc)
        raise HTTPException(status_code=500, detail=f"Failed to list documents: {exc}")


@router.delete(
    "/document/{filename}",
    response_model=DeleteResponse,
    summary="Delete a document from all indexes",
    description=(
        "Removes all Pinecone vectors and BM25 index entries for the given filename. "
        "The chunker parent-context stores are NOT updated here — they are "
        "naturally updated on the next ingest_file() call for the same file. "
        "filename must exactly match the name used during ingestion."
    ),
)
async def delete_document(
    filename: str,
    vector_store=Depends(get_pinecone_store),
    bm25_store=Depends(get_bm25_store),
) -> DeleteResponse:
    """
    Delete all data for a document from Pinecone and BM25, then persist BM25.

    Both stores are cleaned sequentially. Errors from one store are logged
    but do NOT abort the other — partial cleanup is better than no cleanup.
    The cleaned BM25 state is immediately saved to disk.

    Args:
        filename     : URL path parameter — exact filename to delete.
        vector_store : Injected PineconeStore.
        bm25_store   : Injected BM25Store.

    Returns:
        DeleteResponse: Status and description of what was removed.
    """
    if not filename.strip():
        raise HTTPException(status_code=400, detail="Filename cannot be empty.")

    errors: list[str] = []
    bm25_removed = 0

    # ── Delete from Pinecone ──────────────────────────────────────────
    try:
        vector_store.delete_by_source(filename)
    except Exception as exc:
        msg = f"Pinecone deletion error: {exc}"
        logger.error("delete_document: %s", msg)
        errors.append(msg)

    # ── Delete from BM25 + persist ────────────────────────────────────
    try:
        bm25_removed = bm25_store.delete_by_source(filename)
        bm25_store.save(_BM25_STORE_PATH)
    except Exception as exc:
        msg = f"BM25 deletion error: {exc}"
        logger.error("delete_document: %s", msg)
        errors.append(msg)

    if errors:
        return DeleteResponse(
            status="partial_error",
            filename=filename,
            message=f"Partial deletion for '{filename}'. BM25 chunks removed: {bm25_removed}. "
                    f"Errors: {'; '.join(errors)}",
        )

    logger.info(
        "delete_document: '%s' deleted — bm25 %d chunks removed", filename, bm25_removed
    )
    return DeleteResponse(
        status="success",
        filename=filename,
        message=(
            f"Deleted '{filename}' — removed from Pinecone (all vectors) "
            f"and BM25 ({bm25_removed} chunks)."
        ),
    )
