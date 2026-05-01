#!/bin/bash
# Forcast Testing Helper Script
# Usage: ./test.sh [test file or pattern]
# Example: ./test.sh tests/test_database_integration.py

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

# Default to running all tests if no argument provided
TEST_PATH="${1:-tests/}"

# Run tests inside container
echo "Running tests: pytest ${TEST_PATH}"
docker exec ${CONTAINER_NAME} pytest "${TEST_PATH}" -v
