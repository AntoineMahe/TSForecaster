FROM nvcr.io/nvidia/tensorflow:25.02-tf2-py3

WORKDIR /app

# Install system dependencies for PostgreSQL
RUN apt-get update && apt-get install -y --no-install-recommends \
    libpq-dev \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements first for better layer caching
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Note: timeseriesdb will be installed at runtime via volume mount
# See docker-compose.yaml entrypoint command

# Copy application code
COPY . .

# Set environment variables
ENV PYTHONUNBUFFERED=1 \
    TF_CPP_MIN_LOG_LEVEL=2

# Default command (can be overridden in docker-compose)
CMD ["python", "--version"]

