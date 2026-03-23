"""
runpod/handler.py
─────────────────
RunPod Serverless handler — deployed on the GPU farm.

This file runs INSIDE the RunPod container (not locally).
It receives a generation request, runs MusicGen on GPU,
and returns the WAV as a base64 string.

Deploy steps:
  1. Build:  docker build -f runpod/Dockerfile -t yourname/musicgen-runpod .
  2. Push:   docker push yourname/musicgen-runpod
  3. In RunPod dashboard → Serverless → New Endpoint → pick your image
  4. Copy the Endpoint ID → RUNPOD_ENDPOINT_ID in your .env
"""

import base64
import io
import os
import sys

import runpod
import torch
import torchaudio
from audiocraft.models import MusicGen

SAMPLE_RATE = 32_000
QUALITY_PRESETS = {
    "draft":    dict(use_sampling=True, top_k=250, top_p=0.0, temperature=1.0, cfg_coef=3.0),
    "standard": dict(use_sampling=True, top_k=250, top_p=0.0, temperature=1.0, cfg_coef=5.0),
    "hifi":     dict(use_sampling=True, top_k=50,  top_p=0.0, temperature=1.0, cfg_coef=7.0),
}

# Pre-load model at container startup to avoid cold-start on every request
_DEFAULT_MODEL = os.getenv("DEFAULT_MODEL", "facebook/musicgen-medium")
print(f"[handler] Loading model {_DEFAULT_MODEL} ...", file=sys.stderr)
_MODEL_CACHE: dict[str, MusicGen] = {}


def _get_model(model_name: str) -> MusicGen:
    if model_name not in _MODEL_CACHE:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        _MODEL_CACHE[model_name] = MusicGen.get_pretrained(model_name, device=device)
    return _MODEL_CACHE[model_name]


# Warm up the default model
_get_model(_DEFAULT_MODEL)
print("[handler] Model ready.", file=sys.stderr)


def handler(event: dict) -> dict:
    """
    RunPod calls this function with the job input.

    Input (event["input"]):
        prompt       str   Text description of the music
        model_name   str   HuggingFace model id (optional)
        duration_sec int   Length in seconds (4–30)
        quality      str   draft | standard | hifi
        seed         int   Optional fixed seed

    Output:
        audio_b64    str   Base64-encoded WAV bytes
        sample_rate  int   Always 32000
    """
    inp = event.get("input", {})
    prompt: str = inp.get("prompt", "")
    model_name: str = inp.get("model_name") or _DEFAULT_MODEL
    duration_sec: int = int(inp.get("duration_sec", 12))
    quality: str = inp.get("quality", "standard")
    seed: int | None = inp.get("seed")

    if not prompt:
        return {"error": "prompt is required"}

    if seed is not None:
        torch.manual_seed(int(seed))
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(int(seed))

    try:
        model = _get_model(model_name)
        params = {**QUALITY_PRESETS.get(quality, QUALITY_PRESETS["standard"]), "duration": duration_sec}
        model.set_generation_params(**params)

        wav = model.generate([prompt])[0].detach().cpu()
        if wav.ndim == 1:
            wav = wav.unsqueeze(0)

        # Write to in-memory buffer and encode as base64
        buf = io.BytesIO()
        torchaudio.save(buf, wav, sample_rate=SAMPLE_RATE, format="wav")
        buf.seek(0)
        audio_b64 = base64.b64encode(buf.read()).decode("utf-8")

        return {"audio_b64": audio_b64, "sample_rate": SAMPLE_RATE}

    except Exception as exc:
        return {"error": str(exc)}


if __name__ == "__main__":
    runpod.serverless.start({"handler": handler})
