# The viewer behind a login (feedback_clustering/web.py). It reads the runs in RUNS_DIR, and keeps the notes in NOTES_FILE.
FROM python:3.13-slim
WORKDIR /app
COPY pyproject.toml README.md ./
COPY feedback_clustering feedback_clustering
RUN pip install --no-cache-dir ".[web]"
ENV RUNS_DIR=/data NOTES_FILE=/data/notes.db
CMD ["sh", "-c", "exec uvicorn --factory feedback_clustering.web:app_from_env --host 0.0.0.0 --port ${PORT:-8080}"]
