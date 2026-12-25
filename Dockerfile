# Dockerfile for Log Anomaly Investigation Environment
# OpenEnv AI Hackathon Submission
#
# Build: docker build -t log-anomaly-env:latest .
# Run:   docker run -p 8000:8000 log-anomaly-env:latest

FROM python:3.11-slim

COPY --from=ghcr.io/astral-sh/uv:0.13.4 /uv /usr/local/bin/uv

# Install system dependencies for log analysis commands
RUN apt-get update && apt-get install -y --no-install-recommends \
    grep \
    gawk \
    sed \
    coreutils \
    diffutils \
    file \
    findutils \
    procps \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Create user for HuggingFace Spaces (runs as user ID 1000)
RUN useradd -m -u 1000 user
USER user

# Set environment variables
ENV HOME=/home/user \
    PATH=/home/user/app/.venv/bin:$PATH \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    PYTHONUNBUFFERED=1 \
    LOG_ANOMALY_LOG_LEVEL=INFO

WORKDIR $HOME/app

# Install locked dependencies first for better caching
COPY --chown=user pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --extra baseline --no-install-project --no-cache

# Copy all project files
COPY --chown=user . $HOME/app

# Install the package
RUN uv sync --locked --no-dev --extra baseline --no-cache

# Create directories for outputs
RUN mkdir -p $HOME/app/outputs/logs $HOME/app/outputs/evals

# Expose port
EXPOSE 8000

# Health check
HEALTHCHECK --interval=30s --timeout=3s --start-period=5s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# Run the server
CMD ["uvicorn", "server.app:app", "--host", "0.0.0.0", "--port", "8000"]
