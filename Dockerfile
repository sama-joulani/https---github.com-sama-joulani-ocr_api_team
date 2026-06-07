# Multi-stage Dockerfile, CPU build by default.
# Switch the base image and install paddlepaddle-gpu for a CUDA build.
#
# Build:   docker build -t ocr-api .
# Run:     docker run --rm -p 8000:8000 ocr-api

FROM python:3.11-slim AS base

# System libs needed by OpenCV and PaddleOCR
# - libgl1, libglib2.0-0: OpenCV runtime
# - libgomp1: paddle's OpenMP runtime
RUN apt-get update \
 && apt-get install -y --no-install-recommends \
        libgl1 \
        libglib2.0-0 \
        libgomp1 \
        curl \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install python deps first for better layer caching
COPY pyproject.toml ./
RUN pip install --no-cache-dir --upgrade pip \
 && pip install --no-cache-dir .

# Copy application code
COPY app ./app

EXPOSE 8000

# Use a single uvicorn worker by default. For production scale up via
# `gunicorn -k uvicorn.workers.UvicornWorker -w N` or run multiple replicas.
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
