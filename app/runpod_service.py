import base64
import os
import time
import httpx
from tenacity import retry, stop_after_attempt, wait_exponential
from app.config import settings

RUNPOD_BASE = "https://api.runpod.ai/v2"


def _headers() -> dict[str, str]:
    if not settings.runpod_api_key:
        raise RuntimeError("RUNPOD_API_KEY is not configured")
    return {"Authorization": f"Bearer {settings.runpod_api_key}"}


@retry(stop=stop_after_attempt(3), wait=wait_exponential(min=2, max=10))
def submit_job(
    prompt: str,
    model_name: str,
    duration_sec: int,
    quality: str,
    seed: int | None,
) -> str:
    if not settings.runpod_endpoint_id:
        raise RuntimeError("RUNPOD_ENDPOINT_ID is not configured")

    url = f"{RUNPOD_BASE}/{settings.runpod_endpoint_id}/run"
    payload = {
        "input": {
            "prompt": prompt,
            "model_name": model_name,
            "duration_sec": duration_sec,
            "quality": quality,
            "seed": seed,
        }
    }

    resp = httpx.post(url, json=payload, headers=_headers(), timeout=30)
    resp.raise_for_status()
    return resp.json()["id"]


def poll_until_done(runpod_job_id: str, output_path: str) -> str:
    if not settings.runpod_endpoint_id:
        raise RuntimeError("RUNPOD_ENDPOINT_ID is not configured")

    url = f"{RUNPOD_BASE}/{settings.runpod_endpoint_id}/status/{runpod_job_id}"
    deadline = time.time() + settings.runpod_timeout_sec

    while time.time() < deadline:
        resp = httpx.get(url, headers=_headers(), timeout=30)
        resp.raise_for_status()
        data = resp.json()
        status = data.get("status")

        if status == "COMPLETED":
            audio_b64 = data["output"]["audio_b64"]
            wav_bytes = base64.b64decode(audio_b64)
            os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
            with open(output_path, "wb") as f:
                f.write(wav_bytes)
            return output_path

        if status in ("FAILED", "CANCELLED", "TIMED_OUT"):
            error = data.get("error", "Unknown RunPod error")
            raise RuntimeError(f"RunPod job {runpod_job_id} {status}: {error}")

        time.sleep(5)

    raise TimeoutError(f"RunPod job {runpod_job_id} did not finish in time")
