# Multi-stage Dockerfile for the FastAPI model server.
#
# Stage 1 (builder): install dependencies into a venv we can copy.
# Stage 2 (runtime): minimal slim image, non-root user, no build toolchain.
#
# Build:    docker build -f src/serving/Dockerfile -t mlops-serving:dev .
# Run:      docker run --rm -p 8000:8000 \
#               -e MLOPS_MODEL_REGISTRY_DIR=/var/lib/registry \
#               -e MLOPS_MODEL_NAME=income_model \
#               -v "$PWD/registry:/var/lib/registry:ro" \
#               mlops-serving:dev
#
# The registry is mounted read-only — the server never writes to it.

# --------------------------------------------------------------------------- #
# Stage 1 — builder                                                           #
# --------------------------------------------------------------------------- #
FROM python:3.11-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

# Build deps for xgboost, scipy, etc. Removed in the runtime stage.
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        build-essential \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /build
COPY pyproject.toml ./
# Resolve into a venv so we can copy a self-contained tree to the runtime image.
RUN python -m venv /opt/venv \
    && /opt/venv/bin/pip install --upgrade pip \
    && /opt/venv/bin/pip install \
        "fastapi>=0.110" \
        "uvicorn[standard]>=0.27" \
        "pydantic>=2.6" \
        "pydantic-settings>=2.2" \
        "PyYAML>=6.0" \
        "pandas>=2.1" \
        "numpy>=1.26" \
        "scipy>=1.11" \
        "scikit-learn>=1.4" \
        "xgboost>=2.0" \
        "joblib>=1.3" \
        "pyarrow>=15"

# --------------------------------------------------------------------------- #
# Stage 2 — runtime                                                           #
# --------------------------------------------------------------------------- #
FROM python:3.11-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:$PATH" \
    PYTHONPATH=/app

# libgomp is the only runtime dep xgboost needs; build-essential stays out.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 curl \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --system --gid 1001 app \
    && useradd --system --uid 1001 --gid app --home-dir /app --shell /sbin/nologin app

COPY --from=builder /opt/venv /opt/venv

WORKDIR /app
COPY --chown=app:app src/ /app/src/
COPY --chown=app:app params.yaml /app/params.yaml

USER app

EXPOSE 8000

# Liveness check baked into the image so orchestrators that don't supply one
# (or local docker-compose) still get sensible behaviour.
HEALTHCHECK --interval=30s --timeout=3s --start-period=10s --retries=3 \
    CMD curl --fail --silent http://127.0.0.1:8000/healthz || exit 1

CMD ["uvicorn", "src.serving.app:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "2"]

