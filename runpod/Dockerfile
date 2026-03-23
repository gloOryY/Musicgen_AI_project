# ── RunPod GPU worker image ──────────────────────────────────────────────────
# Builds a serverless handler that runs MusicGen on an NVIDIA GPU.
#
# Build & push:
#   docker build -f runpod/Dockerfile -t yourname/musicgen-runpod:latest .
#   docker push yourname/musicgen-runpod:latest
#
# Then create a RunPod Serverless Endpoint pointing to this image.

FROM runpod/base:0.4.4-cuda11.8.0

# System deps
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg libsndfile1 git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install PyTorch with CUDA support first
RUN pip install --no-cache-dir \
    torch==2.1.2+cu118 torchaudio==2.1.2+cu118 \
    --index-url https://download.pytorch.org/whl/cu118

# Install audiocraft and RunPod SDK
RUN pip install --no-cache-dir \
    runpod==1.7.3 \
    audiocraft @ git+https://github.com/facebookresearch/audiocraft.git \
    soundfile==0.12.1

COPY runpod/handler.py .

# Pre-download the default model into the image layer (optional but speeds up cold start)
# Comment out if you want a smaller image and are OK with ~1 min cold start:
ARG MODEL=facebook/musicgen-medium
ENV DEFAULT_MODEL=${MODEL}
RUN python -c "from audiocraft.models import MusicGen; MusicGen.get_pretrained('${MODEL}')"

CMD ["python", "-u", "handler.py"]
