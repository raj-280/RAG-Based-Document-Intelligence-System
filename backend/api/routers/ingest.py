"""
ingest.py — Document ingestion router.

POST /api/v1/ingest accepts a multipart/form-data file upload, saves it
to UPLOAD_DIR, runs RAGChain.ingest_file(), then schedules temp file
cleanup via BackgroundTasks.

RAGChain.ingest_file() now returns a plain dict:
    {chunks_created, filename, status, message}
so this router maps that directly to the IngestResponse schema.

The full advanced pipeline triggered by ingest_file():
    DocumentProcessor → HierarchicalChunker (L1/L2/L3)
    → Embedder (BGE) → PineconeStore.upsert_chunks()
    → BM25Store.build_index() + save()
    → HierarchicalChunker.save_stores()
"""

import shutil
from pathlib import Path

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, UploadFile, File

from api.dependencies import get_rag_chain
from api.schemas import IngestResponse
from config.settings import settings
from utils.logger import get_logger

logger = get_logger(__name__)

router = APIRouter(prefix="/api/v1", tags=["Ingestion"])

_ALLOWED_EXTENSIONS = {".pdf", ".xlsx", ".xls", ".xlsm"}


def _delete_file(path: Path) -> None:
    """
    Delete a temporary file after the response has been sent.

    Called as a FastAPI BackgroundTask so file cleanup doesn't add latency.
    Silently ignores errors (file may already be gone).

    Args:
        path (Path): Temp file path in UPLOAD_DIR.

    Returns:
        None
    """
    try:
        path.unlink(missing_ok=True)
        logger.debug("_delete_file: removed '%s'", path)
    except Exception as exc:
        logger.warning("_delete_file: could not remove '%s': %s", path, exc)


@router.post(
    "/ingest",
    response_model=IngestResponse,
    summary="Ingest a document into the RAG index",
    description=(
        "Upload a PDF or Excel file. The full advanced pipeline runs: "
        "text extraction → hierarchical chunking (L1/L2/L3) → BGE embedding → "
        "Pinecone upsert + BM25 rebuild. Returns chunk count and status."
    ),
)
async def ingest_document(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(..., description="PDF (.pdf) or Excel (.xlsx/.xls/.xlsm)."),
    rag_chain=Depends(get_rag_chain),
) -> IngestResponse:
    """
    Accept an uploaded file, run the advanced ingestion pipeline, return stats.

    Steps:
        1. Validate file extension.
        2. Save to UPLOAD_DIR/{filename}.
        3. Schedule temp file deletion via BackgroundTasks (runs after response).
        4. Call rag_chain.ingest_file(path) — full L1/L2/L3 + embed + index pipeline.
        5. Return IngestResponse mapped from result dict.

    Args:
        background_tasks : FastAPI BackgroundTasks for post-response cleanup.
        file             : Uploaded file (multipart/form-data).
        rag_chain        : Injected RAGChain singleton (full advanced pipeline).

    Returns:
        IngestResponse: status, filename, chunks_created, message.
    """
    filename = file.filename or "upload"
    extension = Path(filename).suffix.lower()

    if extension not in _ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Unsupported file type '{extension}'. "
                f"Allowed: {sorted(_ALLOWED_EXTENSIONS)}"
            ),
        )

    # ── Save uploaded file to disk ────────────────────────────────────
    save_path = settings.UPLOAD_DIR / filename
    try:
        with open(save_path, "wb") as buf:
            shutil.copyfileobj(file.file, buf)
        logger.info(
            "ingest_document: saved '%s' (%d bytes)", filename, save_path.stat().st_size
        )
    except Exception as exc:
        logger.error("ingest_document: save failed for '%s': %s", filename, exc)
        raise HTTPException(status_code=500, detail=f"Failed to save file: {exc}")
    finally:
        await file.close()

    # Schedule temp file cleanup — runs AFTER response is returned
    background_tasks.add_task(_delete_file, save_path)

    # ── Run full ingestion pipeline ───────────────────────────────────
    try:
        result: dict = rag_chain.ingest_file(save_path)
    except Exception as exc:
        logger.error("ingest_document: pipeline error for '%s': %s", filename, exc, exc_info=True)
        raise HTTPException(status_code=500, detail=f"Ingestion pipeline error: {exc}")

    logger.info(
        "ingest_document: '%s' → status=%s chunks=%d",
        filename,
        result.get("status"),
        result.get("chunks_created", 0),
    )

    return IngestResponse(
        status=result.get("status", "error"),
        filename=result.get("filename", filename),
        chunks_created=result.get("chunks_created", 0),
        message=result.get("message", ""),
    )
