import asyncio
import os
import shutil
from datetime import datetime, timedelta
from pathlib import Path

import re

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import Response
from fastapi.middleware.cors import CORSMiddleware

from api.v1.jobs import router as jobs_router, _jobs
from api.v1.songs import router as songs_router
from config import settings

app = FastAPI(
    title="ChordSync API",
    description="Audio processing service: chord detection + lyric transcription",
    version="0.1.0",
)


async def _cleanup_old_jobs() -> None:
    """
    Delete job directories older than 1 hour every 30 minutes.
    Keeps the server storage from accumulating processed audio files.
    """
    while True:
        await asyncio.sleep(1800)
        storage = Path(settings.storage_path)
        if not storage.exists():
            continue
        cutoff = datetime.now() - timedelta(hours=1)
        for job_dir in storage.iterdir():
            if not job_dir.is_dir():
                continue
            if datetime.fromtimestamp(job_dir.stat().st_mtime) < cutoff:
                shutil.rmtree(job_dir, ignore_errors=True)
                _jobs.pop(job_dir.name, None)
                print(f"[cleanup] Removed expired job: {job_dir.name}")


@app.on_event("startup")
async def startup() -> None:
    asyncio.create_task(_cleanup_old_jobs())

# ALLOWED_ORIGINS can be a comma-separated list of URLs in production.
# Defaults to localhost for local development.
_origins = os.getenv("ALLOWED_ORIGINS", "http://localhost:3000")
allowed_origins = [o.strip() for o in _origins.split(",") if o.strip()]

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(jobs_router, prefix="/api/v1")
app.include_router(songs_router, prefix="/api/v1")

_SAFE_NAME = re.compile(r"^[A-Za-z0-9_.-]+$")
_MEDIA_TYPES = {".wav": "audio/wav", ".mp3": "audio/mpeg", ".m4a": "audio/mp4", ".json": "application/json"}


@app.get("/storage/{job_id}/{filename:path}")
async def storage_file(job_id: str, filename: str, request: Request) -> Response:
    """
    Serve job audio (stems, prepared audio) with HTTP Range support.

    iOS Safari only plays <audio> from servers that answer Range requests
    with 206; Starlette 0.37's StaticFiles always sends the whole file.
    """
    parts = [job_id, *filename.split("/")]
    if not all(_SAFE_NAME.match(p) and p not in (".", "..") for p in parts):
        raise HTTPException(status_code=404)
    path = Path(settings.storage_path).joinpath(*parts)
    if not path.is_file():
        raise HTTPException(status_code=404)

    size = path.stat().st_size
    headers = {"Accept-Ranges": "bytes"}
    media_type = _MEDIA_TYPES.get(path.suffix.lower(), "application/octet-stream")
    match = re.match(r"bytes=(\d*)-(\d*)$", request.headers.get("range", ""))
    if not match or not (match.group(1) or match.group(2)):
        return Response(path.read_bytes(), media_type=media_type, headers=headers)

    if match.group(1):
        start = int(match.group(1))
        end = min(int(match.group(2)) if match.group(2) else size - 1, size - 1)
    else:  # suffix range: last N bytes
        start, end = max(size - int(match.group(2)), 0), size - 1
    if start > end or start >= size:
        return Response(status_code=416, headers={"Content-Range": f"bytes */{size}"})

    with path.open("rb") as f:
        f.seek(start)
        chunk = f.read(end - start + 1)
    headers["Content-Range"] = f"bytes {start}-{end}/{size}"
    return Response(chunk, status_code=206, media_type=media_type, headers=headers)


@app.get("/health")
async def health() -> dict:
    return {"status": "ok"}
