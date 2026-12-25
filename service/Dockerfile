# The service: the web app, REST, MCP and a worker in one process. Build it from the root of the repo:
#   docker build -f service/Dockerfile -t feedback-themes .
FROM python:3.12-slim
RUN pip install --no-cache-dir uv
WORKDIR /app/service
ENV PATH="/app/service/.venv/bin:$PATH" XDG_CACHE_HOME=/app/cache UV_COMPILE_BYTECODE=1

# The packages from outside, in a layer that stays when only our code changes.
COPY pyproject.toml /app/
COPY service/pyproject.toml service/uv.lock ./
RUN uv sync --frozen --no-dev --no-cache --no-install-project --no-install-package feedback-clustering

COPY feedback_clustering /app/feedback_clustering
# The model for the embeddings (80 MB), so that a run needs no download. The user below must be able to read it.
RUN PYTHONPATH=/app python -c "from feedback_clustering.minilm import default_cache_dir, fetch_model; fetch_model(default_cache_dir())" \
    && chmod -R a+rX /app/cache

COPY service/clustering_service clustering_service
RUN uv sync --frozen --no-dev --no-cache --no-editable

RUN useradd --system app
USER app
CMD ["python", "-m", "clustering_service", "serve", "--host", "0.0.0.0"]
