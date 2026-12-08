# syntax=docker/dockerfile:1

# ==============================================================================
# Stage 1: Build React + Vite + TypeScript frontend
# ==============================================================================
FROM node:22-slim AS frontend-builder

WORKDIR /build/app/frontend

COPY app/frontend/package.json app/frontend/package-lock.json ./
RUN npm ci

COPY app/frontend/ ./
RUN npm run build

# ==============================================================================
# Stage 2: Python 3.13 FastAPI + DTD (PyTorch + jpegio + upstream DocTamper)
# ==============================================================================
FROM python:3.13-slim AS runtime

ARG UPSTREAM_REPO_URL="https://github.com/qcf-568/DocTamper.git"
ARG UPSTREAM_COMMIT="2d53389932f72941575adbb595377955d366881c"
# Override to https://download.pytorch.org/whl/cu126 (or another CUDA index) for GPU builds.
ARG PYTORCH_INDEX_URL="https://download.pytorch.org/whl/cpu"
# Set --build-arg PREFETCH_CHECKPOINTS=true to bake all ~710 MB weights directly into the image.
ARG PREFETCH_CHECKPOINTS="false"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    DOCTAMPER_CHECKPOINTS_DIR=/app/checkpoints \
    DOCTAMPER_UPSTREAM_DIR=/app/external/DocTamper \
    DOCTAMPER_RESULTS_DIR=/app/results \
    AUTO_DOWNLOAD_CHECKPOINTS=true

WORKDIR /app

# System packages required to compile jpegio, clone upstream DocTamper, and run OpenCV/healthcheck
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    git \
    libglib2.0-0 \
    libjpeg62-turbo-dev \
    && rm -rf /var/lib/apt/lists/*

# Clone upstream DocTamper at the exact verified commit
RUN git clone "${UPSTREAM_REPO_URL}" "${DOCTAMPER_UPSTREAM_DIR}" \
    && git -C "${DOCTAMPER_UPSTREAM_DIR}" checkout "${UPSTREAM_COMMIT}" \
    && rm -rf "${DOCTAMPER_UPSTREAM_DIR}/.git"

# Install uv for fast, deterministic Python dependency installation
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

# Install PyTorch (CPU wheel by default) + backend + ML runtime dependencies
COPY app/backend/requirements.txt app/backend/requirements-ml.txt ./app/backend/
RUN uv pip install --system --no-cache --index-url "${PYTORCH_INDEX_URL}" torch torchvision \
    && uv pip install --system --no-cache -r app/backend/requirements.txt -r app/backend/requirements-ml.txt

# Copy backend source, model library, verified experiment results, helper scripts, and built frontend
COPY pyproject.toml ./
COPY src/ ./src/
COPY app/backend/ ./app/backend/
COPY results/ ./results/
COPY scripts/ ./scripts/
COPY docker-entrypoint.sh ./docker-entrypoint.sh
COPY --from=frontend-builder /build/app/frontend/dist ./app/frontend/dist

RUN chmod +x /app/docker-entrypoint.sh /app/scripts/download_checkpoints.py \
    && mkdir -p "${DOCTAMPER_CHECKPOINTS_DIR}"

# Optionally prefetch & verify weights at build time for fully offline container images
RUN if [ "${PREFETCH_CHECKPOINTS}" = "true" ]; then \
        python /app/scripts/download_checkpoints.py --checkpoints-dir "${DOCTAMPER_CHECKPOINTS_DIR}"; \
    fi

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=180s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8000/api/health || exit 1

ENTRYPOINT ["/app/docker-entrypoint.sh"]
CMD ["uvicorn", "app.backend.main:app", "--host", "0.0.0.0", "--port", "8000"]
