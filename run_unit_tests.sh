#!/bin/bash
# Convenience script to run unit tests
# Can be run locally or in Docker

set -e

# Detect if we're in Docker
if [ -f /.dockerenv ]; then
    echo "Running inside Docker container..."
    python3 run_unit_tests.py "$@"
else
    echo "Running via Docker Compose..."
    docker compose exec tsforecastertraining python3 run_unit_tests.py "$@"
fi
