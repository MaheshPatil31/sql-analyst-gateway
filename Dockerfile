# Multi-mode production image: gateway (FastAPI + mounted /mcp), mcp, or dashboard
FROM python:3.12-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    FASTEMBED_CACHE_PATH=/app/.fastembed_cache \
    HF_HUB_DISABLE_SYMLINKS_WARNING=1 \
    EMBED_THREADS=1 \
    WARMUP_EMBEDDER_ON_STARTUP=false \
    SERVICE_MODE=gateway \
    PORT=8000

WORKDIR /app

# Install project metadata first for layer caching
COPY pyproject.toml README.md semantic_layer.yaml ./
COPY agent ./agent
COPY db ./db
COPY gateway ./gateway
COPY mcp_server ./mcp_server
COPY evals ./evals
COPY dashboard ./dashboard
COPY docker-entrypoint.sh ./docker-entrypoint.sh

RUN pip install --upgrade pip \
    && pip install ".[dashboard]" \
    && python -c "from gateway.cache import warm_local_embedder; warm_local_embedder('BAAI/bge-small-en-v1.5')" \
    && chmod +x /app/docker-entrypoint.sh \
    && useradd --create-home --shell /bin/bash appuser \
    && chown -R appuser:appuser /app

ENV HF_HUB_OFFLINE=1

USER appuser

EXPOSE 8000 8001 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD python -c "import os, urllib.request; port=os.environ.get('PORT','8000'); mode=os.environ.get('SERVICE_MODE','gateway'); path='/healthz' if mode=='gateway' else ('/_stcore/health' if mode=='dashboard' else '/mcp'); urllib.request.urlopen(f'http://127.0.0.1:{port}{path}', timeout=3)" || exit 1

ENTRYPOINT ["/app/docker-entrypoint.sh"]
