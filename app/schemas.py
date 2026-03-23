from typing import Literal
from pydantic import BaseModel, Field


class GenerateTrackRequest(BaseModel):
    prompt: str = Field(..., min_length=5, max_length=1000)
    model_name: str | None = Field(default=None)
    duration_sec: int = Field(default=12, ge=4, le=30)
    quality: Literal["draft", "standard", "hifi"] = Field(default="standard")
    seed: int | None = Field(default=None)
    use_gpu_farm: bool = Field(default=False)


class GenerateTrackResponse(BaseModel):
    job_id: str
    status: str
    backend: str
    status_url: str


class TrackJobResponse(BaseModel):
    job_id: str
    status: str
    prompt: str
    model_name: str
    duration_sec: int
    quality: str
    backend: str
    result_url: str | None = None
    error_message: str | None = None
    created_at: str | None = None


class HealthResponse(BaseModel):
    status: str
    app: str
    gpu_available: bool
    runpod_configured: bool
