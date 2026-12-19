# syntax=docker/dockerfile:1.7
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/models/huggingface \
    TORCH_HOME=/models/torch \
    XDG_CACHE_HOME=/models/cache

RUN apt-get update \
    && apt-get install --yes --no-install-recommends ffmpeg libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Keep dependency installation in a stable layer so source-only changes reuse it.
COPY pyproject.toml README.md requirements.txt ./

RUN --mount=type=cache,target=/root/.cache/pip \
    python -m pip install --upgrade pip \
    && python -m pip install -r requirements.txt

COPY src ./src
COPY scripts ./scripts

RUN python -m pip install --no-deps .

# Fail the image build if the selected Silero backend cannot initialize or infer.
RUN python scripts/smoke_vad.py

ENTRYPOINT ["vta"]
CMD ["--help"]
