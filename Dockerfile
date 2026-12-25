FROM python:3.11-slim

WORKDIR /app

# System deps
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

# CPU build of torch: the default Linux wheel pulls several GB of CUDA libraries.
# Installed first, so that sentence-transformers finds its dependency already there.
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

# Python package: hatchling needs README.md (declared in pyproject) and src/ to build.
# Editable install so that PROJECT_ROOT resolves to /app (where .env, Master1/ and
# mcp_servers.json live) and so that the ./src bind mount in docker-compose is used.
COPY pyproject.toml README.md ./
COPY src/ src/
RUN pip install --no-cache-dir -e .

COPY mcp_servers.json .

# Unprivileged user; its home receives the Hugging Face models
RUN useradd --create-home --uid 1000 app
USER app

# Port
EXPOSE 8000

# Run API server
CMD ["python", "-m", "uvicorn", "rag_m1.api.server:app", "--host", "0.0.0.0", "--port", "8000"]
