# syntax=docker/dockerfile:1
FROM python:3.12-slim AS base

# ffmpeg decodes the audio Whisper reads. libgomp is required by faiss and ctranslate2 and is not
# present in slim images — its absence surfaces as an import error, not a missing-package error.
RUN apt-get update && apt-get install -y --no-install-recommends \
        ffmpeg libgomp1 curl \
    && rm -rf /var/lib/apt/lists/*

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/models

WORKDIR /srv

# Torch from the CPU-only index, before anything that would pull the default build. The default
# Linux wheel bundles CUDA and adds roughly 2 GB to an image that can never use a GPU here.
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch==2.13.0

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY app/ app/
COPY data/fixtures/ data/fixtures/

# Models are cached into a volume at /models rather than baked in: they are large, they change
# independently of the code, and baking them would rebuild the image on every source edit.
RUN mkdir -p /models /srv/data/uploads /srv/faiss_store \
    && useradd --create-home --uid 10001 vox \
    && chown -R vox:vox /models /srv
USER vox

EXPOSE 8001

HEALTHCHECK --interval=30s --timeout=5s --start-period=180s --retries=3 \
    CMD curl -fsS http://localhost:8001/health || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8001"]
