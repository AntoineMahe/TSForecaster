FROM nvcr.io/nvidia/tensorflow:25.02-tf2-py3

WORKDIR /app

# Install system dependencies for PostgreSQL and git
RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    libpq-dev \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements first for better layer caching
COPY requirements.txt .

# Install Python dependencies (includes timeseriesdb from git)
RUN pip install --no-cache-dir -r requirements.txt

# The base image already has ubuntu:ubuntu user with UID/GID 1000:1000
# Create directories with correct permissions
RUN mkdir -p /app/logs /app/checkpoints /app/results && \
    chown -R ubuntu:ubuntu /app

# Copy application code
COPY . .

# Ensure ubuntu user owns all app files
RUN chown -R ubuntu:ubuntu /app

# Set environment variables
ENV PYTHONUNBUFFERED=1 \
    TF_CPP_MIN_LOG_LEVEL=2

# Switch to non-root user (ubuntu)
USER ubuntu

# Default command (can be overridden in docker-compose)
CMD ["python", "--version"]

