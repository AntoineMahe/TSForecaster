# Docker Setup Guide

Complete guide to Docker configuration and usage with TSForecaster.

## Architecture Overview

TSForecaster uses a multi-container Docker setup for development and production:

```
┌─────────────────────┐    ┌──────────────────────┐    ┌─────────────────────┐
│   TSForecaster      │    │    timeseriesdb      │    │     Optional        │
│   Training          │◄──►│    PostgreSQL        │    │   Monitoring        │
│   Container         │    │    Database          │    │   Stack             │
└─────────────────────┘    └──────────────────────┘    └─────────────────────┘
```

### Core Containers

1. **tsforecastertraining**: Main training container with GPU support
2. **postgres**: PostgreSQL database (from timeseriesdb project)
3. **tensorboard**: Optional visualization server
4. **grafana/prometheus**: Optional monitoring stack

## Configuration Files

### docker-compose.yaml
Main configuration for TSForecaster services:

```yaml
version: '3.8'

services:
  tsforecastertraining:
    build:
      context: ..
      dockerfile: TSForecaster/docker/Dockerfile
    container_name: tsforecaster_training
    restart: "no"
    environment:
      POSTGRES_HOST: postgres
      POSTGRES_PORT: 5432
      POSTGRES_DB: ${POSTGRES_DB:-tsforecaster}
      POSTGRES_USER: ${POSTGRES_USER:-tsforecaster_user}
      POSTGRES_PASSWORD: ${POSTGRES_PASSWORD}
    volumes:
      - ./:/app/TSForecaster
      - ./logs:/app/TSForecaster/logs
      - ./checkpoints:/app/TSForecaster/checkpoints
      - ./results:/app/TSForecaster/results
    networks:
      - timeseriesdb_network
    deploy:
      resources:
        reservations:
          devices:
          - driver: "nvidia"
            device_ids: ["0"]
            capabilities: [gpu]

networks:
  timeseriesdb_network:
    external: true
    name: timeseriesdb_timeseriesdb_network
```

### docker-compose.user-data.yaml
Standalone configuration for CSV/HDF5 data (no PostgreSQL):

```yaml
version: '3.8'

services:
  tsforecaster_training:
    build:
      context: .
      dockerfile: docker/Dockerfile.standalone
    container_name: tsforecaster_training
    volumes:
      - ./:/app
      - ${USER_DATA_PATH:-./user_data}:/app/data
    environment:
      - USER_DATA_PATH=/app/data
```

### Dockerfile
Multi-stage build for optimal image size:

```dockerfile
FROM nvcr.io/nvidia/tensorflow:25.02-tf2-py3

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    libpq-dev \
    && rm -rf /var/lib/apt/lists/*

# Install psycopg[binary] for PostgreSQL
RUN pip install -U 'psycopg[binary]>=3.2.0'

# Copy and install timeseriesdb package
COPY timeseriesdb /app/timeseriesdb
RUN pip install -e /app/timeseriesdb

# Copy TSForecaster and install requirements
COPY TSForecaster /app/TSForecaster
WORKDIR /app/TSForecaster
RUN pip install -r requirements.txt

CMD ["bash"]
```

## Usage Patterns

### Development Workflow

#### 1. Long-Running Containers
Keep containers running for efficient development:

```bash
# Start once per session
docker compose up -d

# Execute commands as needed
docker compose exec tsforecastertraining python3 train.py --model LSTM
docker compose exec tsforecastertraining python3 run_unit_tests.py
docker compose exec tsforecastertraining bash

# Stop when done
docker compose down
```

#### 2. Live Code Mounting
Code changes are immediately available in containers:

```bash
# Edit code on host
vim models/lstm.py

# Changes are live in container
docker compose exec tsforecastertraining python3 -c "from models.lstm import LSTM; print('Updated!')"
```

#### 3. Interactive Development
```bash
# Start interactive session
docker compose exec tsforecastertraining bash

# Inside container
python3 train.py --model MLP --epochs 5
pytest tests/test_models_unit.py -v
tensorboard --logdir=logs/tensorboard --host=0.0.0.0
```

### Production Deployment

#### 1. Build Production Image
```bash
# Build optimized image
docker build -t tsforecaster:latest -f docker/Dockerfile.prod .

# Run with specific configuration
docker run -d \
  --name tsforecaster_prod \
  --gpus all \
  -v /data:/app/data \
  -e POSTGRES_HOST=prod-db \
  tsforecaster:latest
```

#### 2. Multi-Stage Deployment
```bash
# Build stage
docker build --target builder -t tsforecaster:builder .

# Runtime stage
docker build --target runtime -t tsforecaster:runtime .
```

## GPU Configuration

### NVIDIA Docker Setup
```bash
# Install nvidia-docker2
distribution=$(. /etc/os-release;echo $ID$VERSION_ID)
curl -s -L https://nvidia.github.io/nvidia-docker/gpgkey | sudo apt-key add -
curl -s -L https://nvidia.github.io/nvidia-docker/$distribution/nvidia-docker.list | sudo tee /etc/apt/sources.list.d/nvidia-docker.list

sudo apt-get update && sudo apt-get install -y nvidia-docker2
sudo systemctl restart docker
```

### GPU Access Verification
```bash
# Test GPU access
docker run --rm --gpus all nvidia/cuda:11.8-base-ubuntu20.04 nvidia-smi

# Check in TSForecaster container
docker compose exec tsforecastertraining python3 -c "
import tensorflow as tf
print('GPUs available:', len(tf.config.list_physical_devices('GPU')))
for gpu in tf.config.list_physical_devices('GPU'):
    print(f'GPU: {gpu}')
"
```

### GPU Resource Limits
```yaml
# Limit GPU memory growth
services:
  tsforecastertraining:
    environment:
      - TF_FORCE_GPU_ALLOW_GROWTH=true
    deploy:
      resources:
        reservations:
          devices:
          - driver: "nvidia"
            device_ids: ["0"]  # Use specific GPU
            capabilities: [gpu]
        limits:
          memory: 16G  # Limit container memory
```

## Networking

### External Networks
Connect to timeseriesdb PostgreSQL:

```yaml
networks:
  timeseriesdb_network:
    external: true
    name: timeseriesdb_timeseriesdb_network
```

### Port Mapping
```yaml
services:
  tensorboard:
    ports:
      - "6006:6006"  # TensorBoard

  grafana:
    ports:
      - "3000:3000"  # Grafana dashboard

  prometheus:
    ports:
      - "9090:9090"  # Prometheus metrics
```

### Service Discovery
```bash
# Containers can communicate by service name
POSTGRES_HOST=postgres  # References postgres service
```

## Volume Management

### Development Volumes
```yaml
volumes:
  - ./:/app/TSForecaster          # Live code mounting
  - ./logs:/app/TSForecaster/logs # Persistent logs
  - ./checkpoints:/app/TSForecaster/checkpoints  # Model checkpoints
  - ./results:/app/TSForecaster/results          # Training results
```

### Data Volumes
```yaml
volumes:
  - ${USER_DATA_PATH:-./user_data}:/app/data  # User data
  - ./example_data:/app/example_data          # Example datasets
```

### Named Volumes
```yaml
volumes:
  postgres_data:
    driver: local

services:
  postgres:
    volumes:
      - postgres_data:/var/lib/postgresql/data
```

## Environment Configuration

### .env File
```bash
# Database configuration
POSTGRES_HOST=postgres
POSTGRES_PORT=5432
POSTGRES_DB=tsforecaster
POSTGRES_USER=tsforecaster_user
POSTGRES_PASSWORD=secure_password

# Data paths
USER_DATA_PATH=./user_data

# Training defaults
DEFAULT_EPOCHS=50
DEFAULT_BATCH_SIZE=32

# GPU configuration
CUDA_VISIBLE_DEVICES=0
TF_FORCE_GPU_ALLOW_GROWTH=true
```

### Environment Override
```yaml
# docker-compose.override.yml
version: '3.8'
services:
  tsforecastertraining:
    environment:
      - DEBUG=true
      - LOG_LEVEL=DEBUG
    volumes:
      - /custom/data:/app/custom_data
```

## Monitoring and Logging

### Container Logs
```bash
# View logs
docker compose logs tsforecastertraining
docker compose logs -f tsforecastertraining  # Follow logs

# Log rotation
docker compose logs --tail=100 tsforecastertraining
```

### Health Checks
```yaml
services:
  tsforecastertraining:
    healthcheck:
      test: ["CMD", "python3", "-c", "import tensorflow as tf; print('OK')"]
      interval: 30s
      timeout: 10s
      retries: 3
      start_period: 60s
```

### Resource Monitoring
```bash
# Monitor resource usage
docker stats

# Container resource limits
docker compose exec tsforecastertraining cat /sys/fs/cgroup/memory/memory.limit_in_bytes
```

## Troubleshooting

### Common Issues

#### Build Failures
```bash
# Clear build cache
docker system prune -a

# Rebuild without cache
docker compose build --no-cache

# Check build context
docker compose build --progress=plain
```

#### Container Won't Start
```bash
# Check container status
docker compose ps

# View startup logs
docker compose logs tsforecastertraining

# Check resource constraints
docker system df
```

#### Network Issues
```bash
# List networks
docker network ls

# Inspect network
docker network inspect timeseriesdb_timeseriesdb_network

# Test connectivity
docker compose exec tsforecastertraining ping postgres
```

#### Permission Issues
```bash
# Fix file permissions
sudo chown -R $USER:$USER .

# Check volume mounts
docker compose exec tsforecastertraining ls -la /app
```

### Debug Commands

#### Container Inspection
```bash
# Enter container
docker compose exec tsforecastertraining bash

# Check environment
docker compose exec tsforecastertraining env

# Inspect container
docker inspect tsforecaster_training
```

#### Resource Usage
```bash
# Memory usage
docker compose exec tsforecastertraining cat /proc/meminfo

# GPU usage
docker compose exec tsforecastertraining nvidia-smi

# Disk usage
docker compose exec tsforecastertraining df -h
```

## Best Practices

### Development
1. **Use long-running containers** for efficiency
2. **Mount code as volumes** for live development
3. **Use .env files** for configuration
4. **Separate data and code volumes**
5. **Use health checks** for reliability

### Production
1. **Use multi-stage builds** for smaller images
2. **Set resource limits** to prevent resource exhaustion
3. **Use secrets management** for sensitive data
4. **Implement proper logging** and monitoring
5. **Use specific image tags** instead of latest

### Security
1. **Don't run as root** in containers
2. **Use secrets** instead of environment variables for passwords
3. **Limit network exposure** with proper port mapping
4. **Scan images** for vulnerabilities
5. **Use read-only filesystems** where possible

## Advanced Configuration

### Custom Dockerfile
```dockerfile
# Custom development image
FROM tsforecaster:base

# Install additional tools
RUN pip install jupyter notebook

# Add custom entrypoint
COPY entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh

ENTRYPOINT ["/entrypoint.sh"]
```

### Multi-Environment Setup
```bash
# Development
docker compose -f docker-compose.yaml -f docker-compose.dev.yaml up

# Production
docker compose -f docker-compose.yaml -f docker-compose.prod.yaml up

# Testing
docker compose -f docker-compose.yaml -f docker-compose.test.yaml up
```

### Scaling Services
```yaml
# Scale training workers
docker compose up --scale tsforecastertraining=3

# Load balancing
services:
  nginx:
    image: nginx
    ports:
      - "80:80"
    depends_on:
      - tsforecastertraining
```

This Docker setup provides a robust, scalable foundation for TSForecaster development and deployment. For more specific use cases, see the [User Guide](../user-guide/) documentation.
