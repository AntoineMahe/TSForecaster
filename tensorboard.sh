#!/bin/bash
# TensorBoard launcher for Forcast experiments
# TensorBoard is now part of the main docker-compose.yaml

set -e

CONTAINER_NAME="tsforecaster_tensorboard"
PORT=${1:-6006}

# Check if logs directory exists
if [ ! -d "logs/tensorboard" ]; then
    echo "Warning: logs/tensorboard directory not found"
    echo "Creating directory..."
    mkdir -p logs/tensorboard
fi

# Count experiments
NUM_EXPERIMENTS=$(find logs/tensorboard -mindepth 1 -maxdepth 1 -type d 2>/dev/null | wc -l)

echo "============================================"
echo "  Forcast TensorBoard Viewer"
echo "============================================"
echo ""

if [ $NUM_EXPERIMENTS -eq 0 ]; then
    echo "No experiments found yet."
    echo "Run a training first with: ./train.sh --product btc_eur_5m --model MLP --epochs 10"
    echo ""
    echo "TensorBoard will still start and auto-detect experiments as they appear."
    echo ""
else
    echo "Found $NUM_EXPERIMENTS experiment(s):"
    find logs/tensorboard -mindepth 1 -maxdepth 1 -type d -exec basename {} \; | sort | sed 's/^/  - /'
    echo ""
fi

# Check if container is running
if docker ps --format '{{.Names}}' | grep -q "^${CONTAINER_NAME}$"; then
    echo "TensorBoard is already running!"
    echo ""
    echo "Access at: http://localhost:${PORT}"
    echo ""
    echo "To restart: docker compose restart tensorboard"
    echo "To stop:    docker compose stop tensorboard"
    echo "View logs:  docker logs ${CONTAINER_NAME} -f"
    echo "============================================"
else
    echo "Starting TensorBoard on port $PORT..."
    echo ""

    # Start TensorBoard service
    TENSORBOARD_PORT=$PORT docker compose up -d tensorboard

    # Wait a moment for startup
    sleep 2

    echo "TensorBoard started!"
    echo ""
    echo "Access at: http://localhost:${PORT}"
    echo ""
    echo "To stop:   docker compose stop tensorboard"
    echo "View logs: docker logs ${CONTAINER_NAME} -f"
    echo "============================================"
fi
