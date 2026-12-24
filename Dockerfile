# Google's Docker Hub mirror: same official image, without Docker Hub's pull limits in Cloud Build and CI.
FROM mirror.gcr.io/library/python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    ALLOW_INDEX_BUILD=0 \
    LOG_TO_FILE=0 \
    LOG_TO_STDOUT=1 \
    LANGSMITH_TRACING=false \
    ANONYMIZED_TELEMETRY=False

WORKDIR /app

# Dependencies first, so code changes don't reinstall them.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Non-root user. The code stays root-owned, so the app can't change it: the index
# in rag_chatbot/chroma_db is read-only to the app, which opens a copy in /tmp.
RUN useradd --create-home --uid 1000 app
COPY rag_chatbot/ rag_chatbot/

USER app

EXPOSE 8000

# Shell form so ${PORT} expands; exec so uvicorn gets SIGTERM directly.
# Single process: the queue-depth cap uses an in-process asyncio.Lock.
CMD exec uvicorn rag_chatbot.rag_api:app --host 0.0.0.0 --port ${PORT:-8000} --ws-max-size 4096
