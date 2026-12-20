"""Ingestion endpoints: PDF documents and YouTube videos."""
from __future__ import annotations

import os
from pathlib import Path

from uuid import UUID

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile

from api.schemas import IngestResponse, VideoIngestRequest
from config import settings
from core import quota
from core.auth import get_current_user
from core.job_queue import enqueue
from core.ratelimit import rate_limit
from db.postgres import create_source
from utils.url_safety import UnsafeURLError, safe_upload_name, validate_video_url

router = APIRouter(
    prefix="/api/ingest", tags=["ingest"],
    dependencies=[Depends(rate_limit("ingest", settings.RATE_LIMIT_INGEST_PER_HOUR, 3600))],
)

# Video file extensions accepted for direct upload.
ALLOWED_VIDEO_EXT = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v"}


async def _save_upload(file: UploadFile, allowed_ext: set[str], max_mb: int,
                       magic: bytes | None = None) -> str:
    """Stream an upload to UPLOAD_DIR under a server-chosen name, enforcing the size
    limit and (optionally) the file's magic bytes. Returns the saved path."""
    try:
        name = safe_upload_name(file.filename, allowed_ext)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    Path(settings.UPLOAD_DIR).mkdir(parents=True, exist_ok=True)
    path = os.path.join(settings.UPLOAD_DIR, name)
    max_bytes = max_mb * 1024 * 1024
    total, first = 0, True
    try:
        with open(path, "wb") as out:
            while chunk := await file.read(1024 * 1024):
                if first and magic and not chunk.startswith(magic):
                    raise HTTPException(status_code=400, detail="File content does not match its type.")
                first = False
                total += len(chunk)
                if total > max_bytes:
                    raise HTTPException(status_code=413, detail=f"File exceeds {max_mb} MB limit.")
                out.write(chunk)
        if total == 0:
            raise HTTPException(status_code=400, detail="Empty file.")
    except HTTPException:
        if os.path.exists(path):
            os.remove(path)
        raise
    return path


def _display_name(filename: str | None) -> str:
    """The user's file name, for display only (never used in a filesystem path)."""
    return os.path.basename((filename or "").replace("\\", "/"))[:200] or "upload"


@router.post("/document", response_model=IngestResponse, status_code=202)
async def ingest_pdf(
    file: UploadFile = File(...),
    user: UUID = Depends(get_current_user),
):
    await quota.consume(user, "ingest")  # before reading the upload, not after
    pdf_path = await _save_upload(file, {".pdf"}, settings.MAX_PDF_SIZE_MB, magic=b"%PDF-")
    name = _display_name(file.filename)
    source_id = await create_source(source_type="document", title=name, filename=name, user_id=user)
    await enqueue(source_id, user, "document", {"pdf_path": pdf_path, "filename": name})
    return IngestResponse(source_id=source_id, status="processing",
                          message="Document ingestion started.")


@router.post("/video", response_model=IngestResponse, status_code=202)
async def ingest_youtube(
    payload: VideoIngestRequest,
    user: UUID = Depends(get_current_user),
):
    try:
        url = validate_video_url(payload.youtube_url)
    except UnsafeURLError as e:
        raise HTTPException(status_code=400, detail=str(e))
    await quota.consume(user, "ingest")
    source_id = await create_source(source_type="video", title="Pending - fetching title",
                                    youtube_url=url, user_id=user)
    await enqueue(source_id, user, "video", {"url": url})
    return IngestResponse(source_id=source_id, status="processing",
                          message="Video ingestion started.")


@router.post("/video-file", response_model=IngestResponse, status_code=202)
async def ingest_video_upload(
    file: UploadFile = File(...),
    user: UUID = Depends(get_current_user),
):
    await quota.consume(user, "ingest")  # before reading the upload, not after
    video_path = await _save_upload(file, ALLOWED_VIDEO_EXT, settings.MAX_VIDEO_SIZE_MB)
    name = _display_name(file.filename)
    source_id = await create_source(source_type="video", title=name, filename=name, user_id=user)
    await enqueue(source_id, user, "video_file", {"video_path": video_path, "filename": name})
    return IngestResponse(source_id=source_id, status="processing",
                          message="Video ingestion started.")
