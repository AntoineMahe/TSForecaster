FROM nvcr.io/nvidia/tensorflow:25.02-tf2-py3

# Accept build args for user/group IDs
ARG USER_ID=1000
ARG GROUP_ID=1000

WORKDIR /app

# Install system dependencies for PostgreSQL
RUN apt-get update && apt-get install -y --no-install-recommends \
    libpq-dev \
    sudo \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements first for better layer caching
COPY requirements.txt .

# Install Python dependencies (as root before user creation)
RUN pip install --no-cache-dir -r requirements.txt

# Create user with same UID/GID as host user
RUN groupadd -g ${GROUP_ID} appuser && \
    useradd -m -u ${USER_ID} -g ${GROUP_ID} -s /bin/bash appuser && \
    echo "appuser ALL=(ALL) NOPASSWD:ALL" >> /etc/sudoers

# Create directories with correct permissions
RUN mkdir -p /app/logs /app/checkpoints /app/results && \
    chown -R appuser:appuser /app

# Note: timeseriesdb will be installed at runtime via volume mount
# See docker-compose.yaml entrypoint command

# Copy application code
COPY . .

# Ensure appuser owns all app files
RUN chown -R appuser:appuser /app

# Set environment variables
ENV PYTHONUNBUFFERED=1 \
    TF_CPP_MIN_LOG_LEVEL=2

# Switch to non-root user
USER appuser

# Default command (can be overridden in docker-compose)
CMD ["python", "--version"]

