# syntax=docker/dockerfile:1.6
FROM python:3.11-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    EMOTION_MODEL_PATH=/data/emotion.pkl

WORKDIR /app

COPY requirements.txt ./
RUN pip install --no-cache-dir uv==0.5.* \
 && uv pip install --system --no-cache -r requirements.txt

COPY emotion ./emotion
COPY README.md LICENSE pyproject.toml ./

# Train on the bundled corpus at build time so the container starts ready.
RUN mkdir -p /data \
 && python -m emotion train --out /data/emotion.pkl --seed 0

EXPOSE 8000

CMD ["uvicorn", "emotion.api:app", "--host", "0.0.0.0", "--port", "8000"]
