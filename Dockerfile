# One image, two roles: the FastAPI backend (default CMD) and the Streamlit UI
# (docker-compose.yml overrides the command). Build: docker build -t text-to-sql .

# ---- build stage: resolve and install dependencies from uv.lock ----
FROM python:3.11-slim AS builder

COPY --from=ghcr.io/astral-sh/uv:0.8.17 /uv /bin/uv

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never

WORKDIR /app

# Dependencies first so code changes don't invalidate this layer.
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-install-project

# Download the embedding model at build time so the first large-schema question
# doesn't wait on (or fail without) network. Must match retrieval.embedding_model.
ARG EMBEDDING_MODEL=all-MiniLM-L6-v2
ENV HF_HOME=/opt/hf-cache
RUN /app/.venv/bin/python -c \
    "from sentence_transformers import SentenceTransformer as S; S('${EMBEDDING_MODEL}')"

# ---- runtime stage ----
FROM python:3.11-slim

RUN useradd --create-home --uid 1000 app

WORKDIR /app

COPY --from=builder /app/.venv /app/.venv
# Owned by app: huggingface_hub may update cache refs when it checks the model.
COPY --from=builder --chown=app:app /opt/hf-cache /opt/hf-cache

ENV PATH="/app/.venv/bin:$PATH" \
    HF_HOME=/opt/hf-cache \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

# Application code, owned by root so the app user cannot modify it. .dockerignore
# keeps out .env, uploads, checkpoints and every database except db/noshow.db.
COPY . .

# The only writable paths: runtime state. docker-compose.yml mounts volumes over
# both; created now so the volumes inherit app ownership.
RUN mkdir -p temp_uploads data && chown app:app temp_uploads data

USER app

EXPOSE 8000 8501

# start-interval: poll every 2s while starting (Docker Engine 25+) instead of
# waiting a full 30s interval before the first check.
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --start-interval=2s --retries=3 \
    CMD python -c "import urllib.request as u; u.urlopen('http://127.0.0.1:8000/health', timeout=4)"

# A single worker on purpose: the upload registry and schema caches live in
# process memory, so a db_id uploaded to one worker would not exist in another.
CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]
