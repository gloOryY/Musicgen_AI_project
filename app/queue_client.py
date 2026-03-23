from celery import Celery
from app.config import settings

celery_client = Celery(
    "musicgen_api_client",
    broker=settings.redis_url,
    backend=settings.redis_url,
)
