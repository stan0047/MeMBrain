# Build the React frontend before building this image:
#   cd frontend && npm install && npm run build
# The image expects the built assets at frontend/dist.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY pyproject.toml ./
COPY src ./src
COPY demo_server.py ./
COPY frontend/dist ./frontend/dist

RUN pip install --no-cache-dir ".[demo]"

# Runtime configuration: PORT is configurable (default 8000).
ENV PORT=8000

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.getenv(\"PORT\", \"8000\")}/api/health', timeout=4)"

CMD ["sh", "-c", "uvicorn demo_server:app --host 0.0.0.0 --port ${PORT:-8000}"]