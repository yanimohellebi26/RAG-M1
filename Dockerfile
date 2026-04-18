FROM python:3.11-slim

WORKDIR /app

# System deps
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Python deps
COPY pyproject.toml .
RUN pip install --no-cache-dir -e ".[dev]" 2>/dev/null || pip install --no-cache-dir .

# App code
COPY src/ src/
COPY mcp_servers.json .

# Port
EXPOSE 8000

# Run API server
CMD ["python", "-m", "uvicorn", "rag_m1.api.server:app", "--host", "0.0.0.0", "--port", "8000"]
