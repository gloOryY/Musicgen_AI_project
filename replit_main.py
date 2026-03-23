"""
replit_main.py
──────────────
Single-process entrypoint for Replit (no docker-compose).

Starts:
  - Celery worker in a background thread
  - FastAPI via uvicorn in the main thread

NOTE: Replit has no GPU. For real generation either:
  a) Set RUNPOD_API_KEY + RUNPOD_ENDPOINT_ID and use use_gpu_farm=true
  b) Use facebook/musicgen-small on CPU (~5-10 min per track)

Usage:
  python replit_main.py
"""

import os
import sys
import threading
import time

# Ensure SQLite fallback if no Postgres is configured
_db_url = os.environ.get("DATABASE_URL", "")
if not _db_url:
    os.environ["DATABASE_URL"] = "sqlite:///./musicgen.db"
    # SQLAlchemy needs a different URL format for SQLite + async compat
    print("[replit] No DATABASE_URL set — using local SQLite: musicgen.db")

_redis_url = os.environ.get("REDIS_URL", "")
if not _redis_url:
    # If no Redis, Celery will use SQLite as both broker and backend (slower but works)
    sqlite_broker = "sqla+sqlite:///./celery_broker.db"
    os.environ["REDIS_URL"] = sqlite_broker
    print(f"[replit] No REDIS_URL set — using SQLite broker: {sqlite_broker}")


def start_worker():
    """Start Celery worker in background."""
    time.sleep(2)  # wait for app to init
    from worker.celery_app import celery_app
    import worker.tasks  # noqa: F401 — register tasks

    argv = [
        "worker",
        "--loglevel=info",
        "--concurrency=1",
        "--without-gossip",
        "--without-mingle",
    ]
    celery_app.worker_main(argv)


if __name__ == "__main__":
    # Start worker in background thread
    worker_thread = threading.Thread(target=start_worker, daemon=True)
    worker_thread.start()

    # Start API
    import uvicorn
    uvicorn.run(
        "app.main:app",
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 8000)),
        reload=False,
    )
