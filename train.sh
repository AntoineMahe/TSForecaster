#!/bin/bash
# Forcast Training Helper Script
# Usage: ./train.sh [arguments to pass to train.py]
# Example: ./train.sh --product btc_eur_5m --model LSTM --epochs 50

set -e

CONTAINER_NAME="tsforecaster_training"

# Check if container is running
if ! docker ps --format '{{.Names}}' | grep -q "^${CONTAINER_NAME}$"; then
    echo "Container '${CONTAINER_NAME}' is not running."
    echo "Starting container with: docker compose up -d"
    docker compose up -d

    # Wait for container to be ready
    echo "Waiting for container to be ready..."
    sleep 3
fi

# Run training command inside container
echo "Running: python train.py $@"
docker exec ${CONTAINER_NAME} python train.py "$@"
