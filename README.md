# TSForecaster

**Experimental time-series forecasting framework with distributional learning and advanced training schemes**

[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)
[![TensorFlow 2.15+](https://img.shields.io/badge/TensorFlow-2.15+-orange.svg)](https://www.tensorflow.org/)
[![Tests](https://img.shields.io/badge/tests-443%20passing-brightgreen.svg)](./tests/)
[![Code style: ruff](https://img.shields.io/badge/code%20style-ruff-000000.svg)](https://github.com/astral-sh/ruff)

> ⚠️ **EXPERIMENTAL SOFTWARE**: This is a hobby project under active development. Features may be incomplete, poorly tested, or subject to breaking changes. Performance claims are based on limited configurations. Not recommended for production use without thorough testing and validation.

---

## Overview

TSForecaster is an experimental framework for time-series forecasting, featuring:

- **13+ Model Architectures**: MLP, CNN, RNN/LSTM/GRU, Attention, Transformers (Informer, Decoder), Multi-Granularity
- **Distributional Forecasting**: Quantile regression with calibration metrics and crossing penalty
- **Advanced Training Schemes**: Uniform, PER (Prioritized Experience Replay), GRAD (Gradient-Based Sampling)
- **Multi-Granularity Learning**: Combine multiple time scales (5m, 1h, 1d) with attention-based fusion
- **Comprehensive Evaluation**: K-fold cross-validation, calibration analysis, prediction intervals
- **Production Infrastructure**: Docker + GPU, PostgreSQL integration, experiment framework

Originally based on [Deep-Model-Identification-Toolbox](https://github.com/AntoineMahe/Deep-Model-Identification-Toolbox), fully migrated to TensorFlow 2.x with extensive enhancements.

---

## Quick Start

### Installation

```bash
# 1. Clone repository
git clone https://github.com/AntoineMahe/TSForecaster.git
cd TSForecaster

# 2. Start PostgreSQL (from timeseriesdb)
see https://github.com/AntoineMahe/timeseriesdb

# 3. Start TSForecaster
docker compose up -d

# 4. Run tests
docker compose exec tsforecastertraining python3 run_unit_tests.py
```

### End-to-End Tutorial

The fastest way to see the framework in action is the end-to-end tutorial.
It walks through data loading, training a baseline plus an MLP, an LSTM,
and an Attention quantile model on a self-contained synthetic dataset,
then prints a comparison table and saves a fan chart for the
distributional model:

```bash
docker compose exec tsforecastertraining python3 examples/tutorial.py
# Outputs: results/tutorial/{metrics.txt, attention_fan_chart_h1.png}
```

### Basic Training

```bash
# Train LSTM model
docker compose exec tsforecastertraining python3 train.py \
  --product btc_eur_5m \
  --model LSTM \
  --epochs 100

# Distributional forecasting with GRAD training
docker compose exec tsforecastertraining python3 train.py \
  --product btc_eur_5m \
  --model MultiHeadAttention \
  --use-distributional \
  --training-scheme grad \
  --epochs 100
```

---

## Using Your Own Data

**TSForecaster is designed to work with your own time-series data!** No PostgreSQL required.

### Quick Start with CSV Data

```bash
# 1. Prepare your data (see example_data/csv/ for format)
mkdir -p user_data/csv
cp /path/to/your/timeseries.csv user_data/csv/

# 2. Configure environment
cp .env.example .env
# Edit .env: Set USER_DATA_PATH=./user_data

# 3. Start TSForecaster (standalone mode)
docker compose -f docker-compose.user-data.yaml up -d

# 4. Train a model
docker exec tsforecaster_training python train.py \
  --source-type csv \
  --data-dir /app/data/csv \
  --product timeseries \
  --model LSTM \
  --epochs 50
```

### Supported Data Formats

- **CSV**: Standard comma-separated values with time column
- **HDF5**: Binary format for large datasets
- **Synthetic**: Built-in test data generation
- **PostgreSQL**: Optional, via timeseriesdb package

### Data Requirements

Your CSV file needs:
1. **Time column**: `time` or `timestamp` (first column)
2. **Feature columns**: Numeric data (e.g., `open`, `high`, `low`, `close`, `volume`)
3. **Chronological order**: Sorted by time
4. **Regular intervals**: Consistent time steps

**Example CSV format:**
```csv
time,open,high,low,close,volume
2024-01-01 00:00:00,42150.50,42200.00,42100.00,42180.25,125.5
2024-01-01 00:05:00,42180.25,42250.00,42150.00,42220.75,98.3
```

### Validation Tool

Validate your data before training:

```bash
docker exec tsforecaster_training python tools/validate_data.py \
  --source-type csv \
  --data-dir /app/data/csv \
  --product mydata
```

### Complete Guide

See **[USER_DATA_GUIDE.md](./USER_DATA_GUIDE.md)** for:
- Detailed format requirements
- Docker volume mounting
- Configuration examples
- Troubleshooting
- Advanced customization

---

## Features

### 🎯 Models

**Feed-forward**: MLP, CNN, Multi-Head CNN
**Recurrent**: RNN, LSTM, GRU
**Attention**: Single-head, Multi-head, Multi-Granularity
**Transformers**: Informer (encoder-decoder), TransformerDecoder (GPT-style)

### 📊 Distributional Forecasting

- **Quantile Regression**: Predict full distribution, not just point estimates
- **Configurable Quantiles**: Default [0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95] for 90% intervals
- **Crossing Penalty**: Ensures valid quantile ordering (q_0.25 < q_0.5 < q_0.75)
- **Calibration Metrics**: Coverage, sharpness, quantile score

### 🚀 Training Schemes

- **Uniform**: Standard random sampling
- **PER**: Prioritized Experience Replay (priority sampling)
- **GRAD**: Gradient-Based Sampling (~50x speedup with loss-based method)

### 🔬 Evaluation

- **K-Fold Cross-Validation**: Robust evaluation with chronological splitting
- **Calibration Analysis**: Prediction interval coverage
- **Visualization Suite**: HTML reports, calibration plots, error analysis

### 🎨 Visualizations

- Multi-step prediction plots
- Error distribution analysis
- Prediction intervals with uncertainty
- Horizon performance degradation
- Interactive HTML reports

---

## Architecture

```
TSForecaster/
├── models/              # Neural network architectures
│   ├── distributional/  # Quantile regression heads
│   └── multi_granularity_attention.py
├── training/            # Training schemes (PER, GRAD, Continuous RNN)
├── visualization/       # Plotting and reporting
├── experiments/         # Experiment framework and configs
├── data_pipeline.py     # Data loading and preprocessing
├── trainer.py           # Main training loop
└── tests/               # 242 unit tests
```

---

## Performance

> ⚠️ **Limited Testing**: Performance claims below are based on specific configurations and limited experiments. Results may vary significantly with different:
> - Model architectures
> - Dataset characteristics
> - Hyperparameters
> - Hardware configurations
>
> **Thorough benchmarking across diverse scenarios has not been conducted.**

- **GRAD Training**: ~50x speedup observed on CPU in limited testing (loss-based vs gradient-based sampling)
- **GPU Support**: NVIDIA CUDA/cuDNN acceleration available but not extensively benchmarked
- **Efficient Pipeline**: PostgreSQL backend with batched operations
- **Multi-Granularity**: Attention-based fusion across time scales (experimental feature)

---

## Documentation

### User Guides
- **[USER_DATA_GUIDE.md](./USER_DATA_GUIDE.md)**: Complete guide to using your own data
- **[example_configs/README.md](./example_configs/README.md)**: Configuration file examples
- **[example_data/csv/README.md](./example_data/csv/README.md)**: Data format examples

### Technical Documentation
- **[docs/REFERENCES.md](./docs/REFERENCES.md)**: Academic papers and citations
- **[docs/ALGORITHM_SOURCES.md](./docs/ALGORITHM_SOURCES.md)**: Detailed algorithm attributions
- **[docs/references.bib](./docs/references.bib)**: BibTeX entries for academic use
- **[visualization/README.md](./visualization/README.md)**: Visualization documentation
- **[CHANGELOG.md](./CHANGELOG.md)**: Version history
- **[experiments/README.md](./experiments/README.md)**: Experiment framework

---

## Requirements

- **Python**: 3.12+
- **TensorFlow**: 2.15+
- **PostgreSQL**: Via [timeseriesdb](https://github.com/yourusername/timeseriesdb) package
- **GPU**: Optional but recommended (NVIDIA with CUDA support)
- **Docker**: For containerized deployment

See [requirements.txt](./requirements.txt) for complete dependencies.

---

## Testing

> ⚠️ **Test Coverage**: While 242 unit tests exist with 99.6% pass rate, this does NOT guarantee correctness or fitness for any particular use case. Tests cover basic functionality but may not catch edge cases, performance issues, or domain-specific problems.

```bash
# Run all tests
docker compose exec tsforecastertraining python3 run_unit_tests.py

# Run specific test suite
docker compose exec tsforecastertraining python3 -m pytest tests/test_models_unit.py -v

# 242 tests, 99.6% pass rate (limited coverage)
```

---

## Examples

### Multi-Granularity Model
```bash
python3 train.py \
  --product btc_eur_5m \
  --model MultiGranularityAttention \
  --use-multi-granularity \
  --granularities 5m 1h 1d \
  --epochs 100
```

### K-Fold Cross-Validation
```bash
python3 train_kfold.py \
  --product btc_eur_5m \
  --model LSTM \
  --use-kfold \
  --n-folds 5 \
  --run-all-folds
```

### YAML-Based Experiments
```bash
python3 experiments/experiment_runner.py \
  --config experiments/btc_multistep_comparison.yaml
```

---

## Paper Reproduction

The framework reproduces the prioritized-sampling claim from the JINT paper
(Mahé et al., simulated Heron USV) on the corresponding archived dataset.

5-fold × 5-seed cross-validation, single-step RMSE:

| Scheme | mean ± std (n=25) | vs uniform | Paper |
|---|---:|---:|---:|
| uniform | 0.0776 ± 0.0030 | — | 0.066–0.082 |
| **PER** (warm-start) | **0.0655 ± 0.0042** | **−15.6%** | −9% to −17% |
| **GRAD** (∂L/∂ŷ) | **0.0670 ± 0.0067** | **−13.7%** | −15% to −21% |

Both PER and GRAD beat the uniform baseline by margins consistent with the
paper's claim. Full setup, per-fold breakdown, and root-cause history are
in [`experiments/paper_reproduction_jint/REPORT.md`](experiments/paper_reproduction_jint/REPORT.md).
Replication: `bash /tmp/run_jint_repro.sh` after setting
`EXTERNAL_DATA_PATH` in `.env` to the boat dataset parent directory.

---

## Contributing

> ⚠️ **Hobby Project**: This is a personal hobby project without formal peer review or governance. Contributions are welcome but may not be reviewed promptly. No guarantees of maintenance or support.

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Install pre-commit hooks (`pre-commit install`)
4. Make your changes
5. Run tests (`python3 run_unit_tests.py`)
6. Commit (`git commit -m 'Add amazing feature'`)
7. Push and create a Pull Request

---

## License

[MIT License](LICENSE) - See LICENSE file for details

---

## Citation

If you use this framework in your research, please cite:

```bibtex
@software{tsforecaster2025,
  title={TSForecaster: Comprehensive Time-Series Forecasting Framework},
  author={Your Name},
  year={2025},
  url={https://github.com/yourusername/TSForecaster}
}
```

---

## Acknowledgments

This project began as a TensorFlow 2.x port of [Deep-Model-Identification-Toolbox](https://github.com/AntoineMahe/Deep-Model-Identification-Toolbox), created with assistance from Claude (Anthropic's AI assistant). The original toolbox provided foundational architectures and training schemes, which were migrated from TensorFlow 1.x to 2.x and extended with:

- Distributional forecasting (quantile regression)
- Advanced transformer models (Informer, Decoder)
- Multi-granularity attention mechanisms
- Enhanced experiment framework and visualization
- PostgreSQL integration via [timeseriesdb](https://github.com/AntoineMahe/timeseriesdb) package

**Note**: The quantile regression implementation is distinct from distributional reinforcement learning (Bellemare et al.) - that remains a future research direction.

---

## Contact

- **Issues**: [GitHub Issues](https://github.com/AntoineMahe/TSForecaster/issues)
- **Documentation**: See [docs/](./docs/)
- **Email**: antoine.mahe.89@proton.me

---

**Status**: Experimental ⚠️ | **Version**: 0.1.0 | **Last Updated**: 2025-12-23

---

## ⚠️ Disclaimer

This software is provided "as-is" without warranty of any kind. It is a hobby project created for learning and experimentation. Users should:

- **Validate thoroughly** before any real-world use
- **Not rely on performance claims** without independent testing
- **Expect bugs, incomplete features, and breaking changes**
- **Not use for critical applications** without extensive validation

The author(s) make no claims about correctness, performance, or suitability for any purpose.
