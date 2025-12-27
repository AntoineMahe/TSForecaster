# Installation Guide

Complete installation instructions for TSForecaster.

## System Requirements

### Minimum Requirements
- **OS**: Linux (Ubuntu 20.04+), macOS, Windows with WSL2
- **RAM**: 8GB minimum, 16GB recommended
- **Storage**: 10GB free space
- **Docker**: Docker Engine 20.10+ and Docker Compose 2.0+

### Recommended for GPU Training
- **GPU**: NVIDIA GPU with 6GB+ VRAM
- **CUDA**: Compatible with TensorFlow 2.15+
- **nvidia-docker2**: For GPU access in containers

## Installation Methods

### Method 1: Docker (Recommended)

This is the easiest and most reliable installation method.

#### 1. Install Docker
```bash
# Ubuntu/Debian
curl -fsSL https://get.docker.com -o get-docker.sh
sudo sh get-docker.sh
sudo usermod -aG docker $USER
# Log out and back in

# macOS
# Install Docker Desktop from https://docker.com

# Windows
# Install Docker Desktop with WSL2 backend
```

#### 2. Install NVIDIA Docker (GPU Support)
```bash
# Ubuntu/Debian only
distribution=$(. /etc/os-release;echo $ID$VERSION_ID)
curl -s -L https://nvidia.github.io/nvidia-docker/gpgkey | sudo apt-key add -
curl -s -L https://nvidia.github.io/nvidia-docker/$distribution/nvidia-docker.list | sudo tee /etc/apt/sources.list.d/nvidia-docker.list

sudo apt-get update && sudo apt-get install -y nvidia-docker2
sudo systemctl restart docker

# Test GPU access
docker run --rm --gpus all nvidia/cuda:11.8-base-ubuntu20.04 nvidia-smi
```

#### 3. Clone Repository
```bash
git clone https://github.com/AntoineMahe/TSForecaster.git
cd TSForecaster
```

#### 4. Configure Environment
```bash
# Copy example environment file
cp .env.example .env

# Edit configuration (optional)
nano .env
```

#### 5. Build and Start
```bash
# Build containers
docker compose build

# Start services
docker compose up -d

# Verify installation
docker compose exec tsforecastertraining python3 --version
docker compose exec tsforecastertraining python3 -c "import tensorflow as tf; print(f'TensorFlow: {tf.__version__}')"
```

### Method 2: Native Installation (Advanced)

For development or when Docker is not available.

#### 1. Install Python 3.12+
```bash
# Ubuntu/Debian
sudo apt update
sudo apt install python3.12 python3.12-venv python3.12-dev

# macOS (with Homebrew)
brew install python@3.12

# Windows
# Download from python.org
```

#### 2. Install System Dependencies
```bash
# Ubuntu/Debian
sudo apt install libpq-dev build-essential

# macOS
brew install postgresql

# Windows (WSL2)
sudo apt install libpq-dev build-essential
```

#### 3. Create Virtual Environment
```bash
python3.12 -m venv venv
source venv/bin/activate  # Linux/macOS
# or
venv\Scripts\activate     # Windows
```

#### 4. Install Dependencies
```bash
# Upgrade pip
pip install --upgrade pip

# Install core dependencies
pip install tensorflow>=2.15.0
pip install -r requirements.txt

# Install timeseriesdb (if using PostgreSQL)
git clone https://github.com/AntoineMahe/timeseriesdb.git ../timeseriesdb
pip install -e ../timeseriesdb
```

#### 5. Configure Database (Optional)
```bash
# Install and start PostgreSQL
sudo apt install postgresql postgresql-contrib
sudo systemctl start postgresql
sudo systemctl enable postgresql

# Create database and user
sudo -u postgres psql
CREATE DATABASE tsforecaster;
CREATE USER tsforecaster_user WITH PASSWORD 'your_password'; # pragma: allowlist secret
GRANT ALL PRIVILEGES ON DATABASE tsforecaster TO tsforecaster_user;
\q
```

## Database Setup (Optional)

TSForecaster supports multiple data sources. PostgreSQL setup is optional.

### Option 1: Use timeseriesdb Package
```bash
# Clone timeseriesdb repository
git clone https://github.com/AntoineMahe/timeseriesdb.git ../timeseriesdb

# Start PostgreSQL with Docker
cd ../timeseriesdb
docker compose up -d postgres

# Return to TSForecaster
cd ../TSForecaster
```

### Option 2: Use Your Own PostgreSQL
```bash
# Update .env file with your database credentials
POSTGRES_HOST=localhost
POSTGRES_PORT=5432
POSTGRES_DB=your_database
POSTGRES_USER=your_user
POSTGRES_PASSWORD=your_password
```

### Option 3: Use CSV/HDF5 Data Only
```bash
# No database setup required
# Use --source-type csv or --source-type hdf5 when training
```

## Verification

### Test Installation
```bash
# Docker installation
docker compose exec tsforecastertraining python3 run_unit_tests.py

# Native installation
python3 run_unit_tests.py
```

### Test GPU Access (if applicable)
```bash
# Docker
docker compose exec tsforecastertraining python3 -c "import tensorflow as tf; print('GPUs:', len(tf.config.list_physical_devices('GPU')))"

# Native
python3 -c "import tensorflow as tf; print('GPUs:', len(tf.config.list_physical_devices('GPU')))"
```

### Test Database Connection (if using PostgreSQL)
```bash
# Docker
docker compose exec tsforecastertraining python3 test_docker_db.py

# Native
python3 test_docker_db.py
```

### Run Sample Training
```bash
# Docker
docker compose exec tsforecastertraining python3 train.py --source-type synthetic --model MLP --epochs 5

# Native
python3 train.py --source-type synthetic --model MLP --epochs 5
```

## Configuration

### Environment Variables (.env)
```bash
# Database (optional)
POSTGRES_HOST=postgres
POSTGRES_PORT=5432
POSTGRES_DB=tsforecaster
POSTGRES_USER=tsforecaster_user
POSTGRES_PASSWORD=your_password

# Data paths
USER_DATA_PATH=./user_data

# Training defaults
DEFAULT_EPOCHS=50
DEFAULT_BATCH_SIZE=32
```

### Docker Compose Override
Create `docker-compose.override.yml` for custom settings:
```yaml
version: '3.8'
services:
  tsforecastertraining:
    volumes:
      - /your/custom/data:/app/data/custom
    environment:
      - CUSTOM_SETTING=value
```

## Troubleshooting

### Common Issues

#### Docker Build Fails
```bash
# Clear Docker cache
docker system prune -a

# Rebuild without cache
docker compose build --no-cache
```

#### Permission Denied
```bash
# Add user to docker group
sudo usermod -aG docker $USER
# Log out and back in

# Fix file permissions
sudo chown -R $USER:$USER .
```

#### GPU Not Available
```bash
# Check NVIDIA drivers
nvidia-smi

# Verify nvidia-docker2
docker run --rm --gpus all nvidia/cuda:11.8-base-ubuntu20.04 nvidia-smi

# Check Docker Compose GPU config
grep -A 5 "deploy:" docker-compose.yaml
```

#### Database Connection Failed
```bash
# Check if PostgreSQL is running
docker compose -f ../timeseriesdb/docker-compose.yaml ps

# Verify network connectivity
docker network ls | grep timeseriesdb

# Test connection manually
docker compose exec tsforecastertraining python3 -c "
from database.dbmanager import DBManager
try:
    with DBManager() as db:
        print('Database connection successful')
except Exception as e:
    print(f'Database connection failed: {e}')
"
```

#### Out of Memory
```bash
# Reduce batch size in training
--batch-size 16

# Use smaller models
--hidden-units 32 16

# Monitor memory usage
docker stats
```

### Getting Help

1. **Check logs**: `docker compose logs tsforecastertraining`
2. **Review documentation**: See [docs/](../README.md)
3. **Search issues**: Check GitHub issues for similar problems
4. **Create issue**: Open a new GitHub issue with:
   - System information (`uname -a`, `docker --version`)
   - Error messages and logs
   - Steps to reproduce

## Next Steps

After successful installation:

1. **Quick Start**: Follow the [Quick Start Guide](quickstart.md)
2. **Docker Setup**: Learn about [Docker configuration](docker-setup.md)
3. **Training**: Read the [Training Models](../user-guide/training-models.md) guide
4. **Data**: Review [Data Formats](../user-guide/data-formats.md) for using your own data

## Uninstallation

### Docker Installation
```bash
# Stop and remove containers
docker compose down

# Remove images (optional)
docker rmi $(docker images "tsforecaster*" -q)

# Remove volumes (optional - deletes data)
docker volume rm $(docker volume ls -q | grep tsforecaster)
```

### Native Installation
```bash
# Deactivate virtual environment
deactivate

# Remove virtual environment
rm -rf venv

# Remove cloned repository
cd .. && rm -rf TSForecaster
```
