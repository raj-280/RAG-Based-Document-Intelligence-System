"""
images.py — Serves saved PDF image files by image_id.

GET /api/v1/image/{image_id}
    Looks up data/images/{image_id}.png on disk and returns it as a PNG
    FileResponse. Used by the Streamlit frontend to display images that
    were extracted and saved during PDF ingestion.

Security:
    The image_id is sanitised before building the file path to prevent
    directory traversal attacks (e.g. image_id = "../../etc/passwd").
    Only alphanumeric characters and underscores are allowed through.
"""

from pathlib import Path

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

from config.settings import settings
from utils.logger import get_logger

logger = get_logger(__name__)

router = APIRouter(prefix="/api/v1", tags=["Images"])


@router.get(
    "/image/{image_id}",
    summary="Serve a saved image by ID",
    description=(
        "Returns the PNG image file saved during PDF ingestion for the given image_id. "
        "The image_id is stored in chunk metadata as 'image_id' and follows the pattern "
        "'{sanitised_filename}_p{page_number}_i{image_index}'."
    ),
)
async def get_image(image_id: str) -> FileResponse:
    """
    Serve a PNG image file by its image_id.

    Sanitises the image_id to prevent path traversal, then looks for the
    file at settings.IMAGE_DIR / {safe_id}.png. Returns the file as a
    FileResponse if it exists, or a 404 if it does not.

    Args:
        image_id (str): The image identifier from chunk metadata,
                        e.g. "report_pdf_p3_i0".

    Returns:
        FileResponse: The PNG image file with media_type="image/png".

    Raises:
        HTTPException 400: If image_id is empty after sanitisation.
        HTTPException 404: If no PNG file exists for this image_id.
    """
    # Sanitise to prevent path traversal — keep only alphanumeric + underscores
    import re
    safe_id = re.sub(r"[^a-zA-Z0-9_]", "", image_id)

    if not safe_id:
        logger.warning("get_image: empty image_id after sanitisation (raw='%s')", image_id)
        raise HTTPException(
            status_code=400,
            detail=(
                f"Invalid image_id '{image_id}'. "
                "image_id must contain only alphanumeric characters and underscores."
            ),
        )

    image_path = settings.IMAGE_DIR / f"{safe_id}.png"

    if not image_path.exists():
        logger.warning(
            "get_image: image not found — '%s' (looked in '%s')",
            safe_id, settings.IMAGE_DIR,
        )
        raise HTTPException(
            status_code=404,
            detail=(
                f"Image '{safe_id}' not found in {settings.IMAGE_DIR}. "
                "The image file may have been deleted. "
                "Re-ingest the source document to restore it."
            ),
        )

    logger.debug("get_image: serving '%s'", image_path)
    return FileResponse(
        path=str(image_path),
        media_type="image/png",
        filename=f"{safe_id}.png",
    )
