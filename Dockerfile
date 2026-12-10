# syntax=docker/dockerfile:1
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# Default image: embeddings through OpenRouter, so the container stays small and
# fits Render's free 512 MB instance. Build with --build-arg LOCAL_EMBEDDINGS=1 to
# add fastembed and bake a local model into the image instead.
ARG LOCAL_EMBEDDINGS=0
ARG LOCAL_EMBEDDING_MODEL=sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
COPY requirements.txt requirements-local.txt ./
RUN if [ "$LOCAL_EMBEDDINGS" = "1" ]; then \
      pip install -r requirements-local.txt && \
      python -c "from fastembed import TextEmbedding; TextEmbedding('${LOCAL_EMBEDDING_MODEL}', cache_dir='/app/.models')"; \
    else \
      pip install -r requirements.txt; \
    fi
ENV EMBEDDING_CACHE_DIR=/app/.models

COPY app ./app

# Commit this image was built from, shown by /health.
ARG GIT_SHA=dev
ENV APP_GIT_SHA=${GIT_SHA}

RUN useradd --uid 10001 --create-home app && chown -R app /app
USER app

EXPOSE 8000
# Render sets PORT; --proxy-headers so client IPs (rate limiting) come from X-Forwarded-For.
CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000} --proxy-headers --forwarded-allow-ips='*'"]
