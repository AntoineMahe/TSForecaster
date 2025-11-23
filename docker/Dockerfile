FROM nvcr.io/nvidia/tensorflow:25.02-tf2-py3

WORKDIR /app

# Copy timeseriesdb package first (from parent context)
COPY timeseriesdb /app/timeseriesdb

# Copy Forcast project
COPY Forcast /app/Forcast

# Install timeseriesdb package
RUN pip install -e /app/timeseriesdb

# Install Forcast requirements (excluding -e ../timeseriesdb which is already installed)
WORKDIR /app/Forcast
RUN pip install -U tensorflow>=2.15.0 keras>=3.0.0 \
    python-dotenv>=1.0.0 \
    numpy>=1.24.0 pandas>=2.0.0 scikit-learn>=1.3.0 \
    h5py>=3.10.0 tables>=3.9.0 \
    matplotlib>=3.7.0 seaborn>=0.13.0 \
    pytest>=7.4.0 pytest-cov>=4.1.0 \
    pyyaml>=6.0.0 tqdm>=4.66.0

