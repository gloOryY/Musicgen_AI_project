import os
from app.musicgen_service import MusicGenService
from worker.celery_app import celery_app
from worker.worker_db import SessionLocal
from worker.worker_models import TrackJob

OUTPUT_DIR = os.getenv("OUTPUT_DIR", "./outputs")


@celery_app.task(name="generate_track", bind=True, max_retries=0)
def generate_track(self, job_id: str):
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    db = SessionLocal()

    try:
        job = db.get(TrackJob, job_id)
        if not job:
            return

        job.status = "running"
        job.error_message = None
        db.commit()

        if job.backend != "local":
            raise RuntimeError("This worker is configured for local MusicGen only.")

        output_path = os.path.abspath(os.path.join(OUTPUT_DIR, f"{job.id}.wav"))

        MusicGenService.generate(
            prompt=job.prompt,
            model_name=job.model_name,
            duration_sec=job.duration_sec,
            output_path=output_path,
            quality=job.quality,
        )

        job.status = "completed"
        job.output_path = output_path
        job.error_message = None
        db.commit()

    except Exception as exc:
        db.rollback()
        job = db.get(TrackJob, job_id)
        if job:
            job.status = "failed"
            job.error_message = str(exc)[:1000]
            db.commit()
        raise
    finally:
        db.close()
