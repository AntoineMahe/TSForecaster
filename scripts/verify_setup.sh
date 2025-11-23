#!/bin/bash
# Setup verification script for Forcast project

set -e

echo "=== Forcast Project Setup Verification ==="
echo ""

# Check Python version
echo "1. Checking Python version..."
python3 --version
echo "   ✓ Python found"
echo ""

# Check if .env exists
echo "2. Checking environment configuration..."
if [ -f ".env" ]; then
    echo "   ✓ .env file exists"
else
    echo "   ⚠ .env file not found"
    echo "   → Copy .env.example to .env and configure it"
fi
echo ""

# Check if Docker is available
echo "3. Checking Docker..."
if command -v docker &> /dev/null; then
    echo "   ✓ Docker found"
    docker --version
else
    echo "   ✗ Docker not found"
fi
echo ""

# Check if docker-compose is available
echo "4. Checking Docker Compose..."
if command -v docker-compose &> /dev/null; then
    echo "   ✓ Docker Compose found"
    docker-compose --version
else
    echo "   ⚠ docker-compose not found, trying 'docker compose'"
    if docker compose version &> /dev/null; then
        echo "   ✓ Docker Compose (plugin) found"
    else
        echo "   ✗ Docker Compose not available"
    fi
fi
echo ""

# Check directory structure
echo "5. Checking directory structure..."
for dir in database tests configs logs checkpoints results scripts model training; do
    if [ -d "$dir" ]; then
        echo "   ✓ $dir/"
    else
        echo "   ✗ $dir/ missing"
    fi
done
echo ""

# Check key files
echo "6. Checking key files..."
for file in requirements.txt docker-compose.yaml .env.example .gitignore CLAUDE.md; do
    if [ -f "$file" ]; then
        echo "   ✓ $file"
    else
        echo "   ✗ $file missing"
    fi
done
echo ""

# Try to check PostgreSQL
echo "7. Checking PostgreSQL container..."
if docker ps -a --format '{{.Names}}' | grep -q "forcast_postgres"; then
    if docker ps --format '{{.Names}}' | grep -q "forcast_postgres"; then
        echo "   ✓ PostgreSQL container running"
    else
        echo "   ⚠ PostgreSQL container exists but not running"
        echo "   → Run: docker-compose up -d postgres"
    fi
else
    echo "   ⚠ PostgreSQL container not created"
    echo "   → Run: docker-compose up -d postgres"
fi
echo ""

echo "=== Setup Verification Complete ==="
echo ""
echo "Next steps:"
echo "1. If .env doesn't exist: cp .env.example .env (and configure)"
echo "2. Start PostgreSQL: docker-compose up -d postgres"
echo "3. Install dependencies: pip install -r requirements.txt"
echo "4. Proceed to Phase 1: Database Integration"
