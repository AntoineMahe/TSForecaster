#!/bin/bash
# Simple TensorBoard launcher for Forcast experiments

# Default port
PORT=${1:-6006}

# Check if logs directory exists
if [ ! -d "logs/tensorboard" ]; then
    echo "Error: logs/tensorboard directory not found"
    echo "Have you run any training experiments yet?"
    exit 1
fi

# Count experiments
NUM_EXPERIMENTS=$(find logs/tensorboard -mindepth 1 -maxdepth 1 -type d | wc -l)

if [ $NUM_EXPERIMENTS -eq 0 ]; then
    echo "No experiments found. Run a training first!"
    exit 1
fi

echo "============================================"
echo "  Forcast TensorBoard Viewer"
echo "============================================"
echo ""
echo "Found $NUM_EXPERIMENTS experiment(s):"
find logs/tensorboard -mindepth 1 -maxdepth 1 -type d -exec basename {} \; | sort | sed 's/^/  - /'
echo ""
echo "Starting TensorBoard on port $PORT..."
echo ""
echo "Access at: http://localhost:$PORT"
echo ""
echo "To stop: docker compose -f docker-compose.tensorboard.yaml down"
echo "============================================"
echo ""

# Stop existing tensorboard if running
docker compose -f docker-compose.tensorboard.yaml down 2>/dev/null

# Start TensorBoard with custom port
TENSORBOARD_PORT=$PORT docker compose -f docker-compose.tensorboard.yaml up
