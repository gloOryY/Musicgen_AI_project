import os
import uuid
from fastapi import Depends, FastAPI, HTTPException, status
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.orm import Session
from sqlalchemy import select, desc

from app.auth import get_current_user
from app.config import settings
from app.db import Base, engine, get_db
from app.models import TrackJob
from app.queue_client import celery_client
from app.schemas import (
    GenerateTrackRequest,
    GenerateTrackResponse,
    HealthResponse,
    TrackJobResponse,
)

app = FastAPI(
    title="MusicGen REST API",
    description=(
        "REST API для локальной генерации музыки через Celery worker.\n\n"
        "1. POST /tracks/generate — создать задачу\n"
        "2. GET /tracks/{job_id} — смотреть статус\n"
        "3. GET /tracks/{job_id}/result — скачать WAV"
    ),
    version="2.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
def on_startup():
    os.makedirs(settings.output_dir, exist_ok=True)
    os.makedirs(settings.temp_dir, exist_ok=True)
    Base.metadata.create_all(bind=engine)


@app.get("/health", response_model=HealthResponse, tags=["System"])
def health():
    gpu_visible_here = os.path.exists("/dev/nvidia0") or os.path.exists("/dev/nvidiactl")
    return HealthResponse(
        status="ok",
        app=settings.app_name,
        gpu_available=gpu_visible_here,
        runpod_configured=False,
    )


@app.post(
    "/tracks/generate",
    response_model=GenerateTrackResponse,
    status_code=status.HTTP_202_ACCEPTED,
    tags=["Tracks"],
)
def create_track(
    payload: GenerateTrackRequest,
    db: Session = Depends(get_db),
    user=Depends(get_current_user),
):
    if payload.use_gpu_farm:
        raise HTTPException(
            status_code=400,
            detail="This compose setup is local-only. Set use_gpu_farm=false.",
        )

    job_id = str(uuid.uuid4())
    duration_sec = min(payload.duration_sec, settings.max_duration_sec)
    model_name = payload.model_name or settings.default_model
    quality = payload.quality or settings.default_quality

    job = TrackJob(
        id=job_id,
        prompt=payload.prompt,
        model_name=model_name,
        duration_sec=duration_sec,
        quality=quality,
        status="queued",
        backend="local",
        user_id=user["user_id"],
    )
    db.add(job)
    db.commit()

    celery_client.send_task("generate_track", args=[job_id])

    return GenerateTrackResponse(
        job_id=job_id,
        status="queued",
        backend="local",
        status_url=f"/tracks/{job_id}",
    )


@app.get("/tracks/{job_id}", response_model=TrackJobResponse, tags=["Tracks"])
def get_track_job(
    job_id: str,
    db: Session = Depends(get_db),
    user=Depends(get_current_user),
):
    job = db.get(TrackJob, job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")

    return TrackJobResponse(
        job_id=job.id,
        status=job.status,
        prompt=job.prompt,
        model_name=job.model_name,
        duration_sec=job.duration_sec,
        quality=job.quality,
        backend=job.backend,
        result_url=f"/tracks/{job.id}/result" if job.status == "completed" else None,
        error_message=job.error_message,
        created_at=job.created_at.isoformat() if job.created_at else None,
    )


@app.get("/tracks/{job_id}/result", tags=["Tracks"])
def get_track_result(
    job_id: str,
    db: Session = Depends(get_db),
    user=Depends(get_current_user),
):
    job = db.get(TrackJob, job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")

    if job.status != "completed" or not job.output_path:
        raise HTTPException(status_code=409, detail="Track is not ready yet")

    if not os.path.exists(job.output_path):
        raise HTTPException(status_code=404, detail="Generated file is missing on disk")

    return FileResponse(
        path=job.output_path,
        media_type="audio/wav",
        filename=f"{job.id}.wav",
    )


@app.get("/tracks", response_model=list[TrackJobResponse], tags=["Tracks"])
def list_tracks(
    limit: int = 20,
    db: Session = Depends(get_db),
    user=Depends(get_current_user),
):
    stmt = select(TrackJob).order_by(desc(TrackJob.created_at)).limit(min(limit, 100))
    jobs = db.scalars(stmt).all()

    return [
        TrackJobResponse(
            job_id=j.id,
            status=j.status,
            prompt=j.prompt,
            model_name=j.model_name,
            duration_sec=j.duration_sec,
            quality=j.quality,
            backend=j.backend,
            result_url=f"/tracks/{j.id}/result" if j.status == "completed" else None,
            error_message=j.error_message,
            created_at=j.created_at.isoformat() if j.created_at else None,
        )
        for j in jobs
    ]
