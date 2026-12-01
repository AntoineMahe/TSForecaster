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

> **PostgreSQL / timeseriesdb is optional.** The framework runs end-to-end on
> CSV files, HDF5 files, or built-in synthetic data — no database setup
> required. See [Data backends](#data-backends-postgresql-vs-file-based)
> below for when each option makes sense.

### Installation (file-based, no database)

```bash
# 1. Clone the repository
git clone https://github.com/AntoineMahe/TSForecaster.git
cd TSForecaster

# 2. Start the standalone (no-database) compose profile
docker compose -f docker-compose.user-data.yaml up -d

# 3. Run the test suite to verify the install
docker compose -f docker-compose.user-data.yaml exec tsforecaster \
  python3 run_unit_tests.py
```

> The standalone compose file uses service name `tsforecaster` (container
> `tsforecaster_training`). The DB-aware compose file (next section)
> uses service `tsforecastertraining`.

### End-to-End Tutorial (synthetic data, no setup)

The fastest way to see the framework in action is the tutorial. It runs
entirely on built-in synthetic data, walks through baseline + MLP + LSTM
+ Attention/quantile, prints a comparison table, and saves a fan chart:

```bash
docker compose -f docker-compose.user-data.yaml exec tsforecaster \
  python3 examples/tutorial.py
# Outputs: results/tutorial/{metrics.txt, attention_fan_chart_h1.png}
```

### Basic Training (zero-setup, built-in synthetic data)

The synthetic data source generates a trainable pattern in-process —
no files to download, no database to configure. Useful for verifying
the install or running smoke tests:

```bash
# Train an LSTM on the 'easy' built-in synthetic pattern
docker compose -f docker-compose.user-data.yaml exec tsforecaster \
  python3 train.py \
    --source-type synthetic \
    --product easy \
    --model LSTM \
    --epochs 20
```

The repo also ships with a tiny CSV under
[`example_data/csv/sample_timeseries.csv`](example_data/csv/sample_timeseries.csv)
for quick experiments without the synthetic generator:

```bash
docker compose -f docker-compose.user-data.yaml exec tsforecaster \
  python3 train.py \
    --source-type csv \
    --data-dir /app/data/csv \
    --product sample_timeseries \
    --model LSTM \
    --epochs 20
```

For the full paper-reproduction harness (5-fold CV on the simulated
Heron USV dataset, both PER and GRAD beating uniform), see
[Paper Reproduction](#paper-reproduction) below.

### Training on your own data (CSV / HDF5)

Drop your file under `user_data/csv/` or `user_data/hdf5/` and point
`--data-dir` / `--product` at it:

```bash
# Train on your own CSV (file: user_data/csv/<your_dataset>.csv)
docker compose -f docker-compose.user-data.yaml exec tsforecaster \
  python3 train.py \
    --source-type csv \
    --data-dir /app/data/csv \
    --product <your_dataset> \
    --model LSTM \
    --epochs 100
```

CSV layout, target columns, and the recommended trajectory-per-file
convention for system-id data are documented in
[`example_data/csv/README.md`](example_data/csv/README.md). The full
"bring your own data" guide is at
[`USER_DATA_GUIDE.md`](USER_DATA_GUIDE.md).

### Optional: with PostgreSQL (timeseriesdb)

Useful if you already have a [timeseriesdb](https://github.com/AntoineMahe/timeseriesdb)
deployment or want database-backed multi-table workflows:

```bash
# Start postgres separately
git clone https://github.com/AntoineMahe/timeseriesdb ../timeseriesdb
cd ../timeseriesdb && docker compose up -d postgres
cd ../TSForecaster

# Start TSForecaster with the DB-aware compose file
docker compose up -d

# Train against a postgres-resident table (replace <product> with the
# table name you ingested into timeseriesdb)
docker compose exec tsforecastertraining python3 train.py \
  --product <product> \
  --model LSTM \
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

# 2. Configure environment (the defaults — USER_DATA_PATH=./user_data —
#    work out of the box; edit .env only if your data lives elsewhere)
cp .env.example .env

# 3. Start TSForecaster (standalone mode)
docker compose -f docker-compose.user-data.yaml up -d

# 4. Train a model (replace `your_dataset` with your CSV's filename
#    minus the .csv extension)
docker compose -f docker-compose.user-data.yaml exec tsforecaster \
  python3 train.py \
    --source-type csv \
    --data-dir /app/data/csv \
    --product your_dataset \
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
2. **Feature columns**: Numeric data (e.g., state and command channels for a controlled platform, or OHLCV columns for a market)
3. **Chronological order**: Sorted by time
4. **Regular intervals**: Consistent time steps

**Example CSV format (system-id / robotics, JINT paper layout):**
```csv
time,v_lin,v_lat,v_rot,cmd_lin,cmd_ang
2017-02-17 10:00:00.00,0.812,0.041,-0.013,0.900,0.000
2017-02-17 10:00:00.04,0.823,0.045,-0.012,0.900,0.000
```

(Financial / OHLCV format is also supported — see [`example_data/csv/README.md`](example_data/csv/README.md) for that variant.)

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

### Data backends: PostgreSQL vs file-based

The framework supports four `--source-type` backends. None of them
require any setup beyond the framework's own container:

| Backend | `--source-type` | When to use |
|---|---|---|
| **CSV** | `csv` | One-off datasets, sharing data with collaborators, small-to-medium files (<10 GB), reproducibility (text-diffable). |
| **HDF5** | `hdf5` | Large datasets, multi-trajectory data (one file per session), faster reads than CSV, native Python ecosystem. |
| **Synthetic** | `synthetic` | Tutorials, smoke tests, framework demos. Generates a sinusoidal pattern in-process. |
| **PostgreSQL** | `postgres` | Long-running multi-product workflows, when you already have a [timeseriesdb](https://github.com/AntoineMahe/timeseriesdb) deployment, when you need cross-product joins or live ingest. |

**File-based backends (CSV / HDF5 / synthetic) are the default and recommended path.** They:

- Run with the standalone compose file
  (`docker-compose.user-data.yaml`) — no postgres container needed.
- Need no migration / schema management.
- Are fully sufficient for every paper-reproduction experiment in this
  repo (`examples/tutorial.py`, `experiments/paper_reproduction/`,
  `experiments/paper_reproduction_jint/`).

**PostgreSQL** is worth the extra setup if any of these apply:

- You already have a populated timeseriesdb instance (e.g. live ingest
  pipeline writing into it).
- You need to join across many products / granularities at query time
  rather than loading separate files.
- You want database-backed experiment tracking
  (`experiment_manager.py` can persist runs to a postgres table).

The PER/GRAD training schemes, distributional forecasting, k-fold CV,
and visualization layer all work identically on either backend; the
choice is purely a data-storage decision. To switch between them after
training, point `--source-type` and `--data-dir`/`--product` at the
new backend — everything downstream (the trainer, evaluator, plots)
is backend-agnostic.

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
- **GRAD**: Gradient-upper-bound prioritization (Katharopoulos & Fleuret 2018, ∂L/∂ŷ); v0.1's loss-magnitude proxy is opt-in via `grad_use_loss_based=True`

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
└── tests/               # 443 unit tests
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

The numbers in this repo (REPORT.md train times, JINT 5-fold runtime,
etc.) come from a single host. Treat them as ballpark values, not
benchmarks — they will be different on your hardware.

**Reference setup** (host where the v0.2 numbers were measured):

| Component | Detail |
|---|---|
| OS | Ubuntu 24.04.4 LTS (kernel 6.17) |
| CPU | AMD Ryzen 5 5600X (6 cores / 12 threads, 3.7 GHz base) |
| RAM | 62 GiB |
| GPU | NVIDIA GeForce RTX 5060 Ti (driver 590.48.01) |
| Container | `tsforecastertraining` (TF 2.17, CUDA via NVIDIA Container Toolkit) |

- **GRAD Training**: paper-correct ∂L/∂ŷ upper-bound (Katharopoulos & Fleuret 2018) computed in one batched backward per superbatch; v0.1's loss-magnitude proxy remains available as an opt-in fast mode.
- **GPU Support**: NVIDIA CUDA/cuDNN acceleration available but not extensively benchmarked.
- **Efficient Pipeline**: file-based (CSV / HDF5) and PostgreSQL backends; both with batched operations and CPU-pinned source tensors to avoid GPU OOM on large datasets.
- **Multi-Granularity**: Attention-based fusion across time scales (experimental feature).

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

> ⚠️ **Test Coverage**: 443 unit tests pass and line coverage is ~76% on the publication-relevant paths. This does NOT guarantee correctness or fitness for any particular use case — tests cover basic functionality but may not catch edge cases, performance issues, or domain-specific problems.

```bash
# Run all tests (DB-aware compose)
docker compose exec tsforecastertraining python3 run_unit_tests.py

# Or with the standalone (no-DB) compose
docker compose -f docker-compose.user-data.yaml exec tsforecaster \
  python3 run_unit_tests.py

# Run a specific test suite
docker compose exec tsforecastertraining python3 -m pytest tests/test_models_unit.py -v

# 443 tests passing, ~76% line coverage on publication paths
```

---

## Examples

### K-Fold Cross-Validation (system-identification dataset)
```bash
# Train an MLP on the boat trajectory dataset with 5-fold CV.
# Replace --product with whatever session/file name you've placed
# under user_data/hdf5/ or as a postgres table.
python3 train_kfold.py \
  --product boat_170217 \
  --source-type hdf5 \
  --data-dir /app/data/external \
  --model MLP \
  --use-kfold \
  --n-folds 5 \
  --run-all-folds
```

### Distributional Forecasting + GRAD training
```bash
# Quantile regression with the v0.2 paper-correct GRAD upper-bound.
# Same recipe used in the JINT paper reproduction harness.
python3 train.py \
  --product boat_170217 \
  --source-type hdf5 \
  --data-dir /app/data/external \
  --model MultiHeadAttention \
  --use-distributional \
  --training-scheme grad \
  --superbatch-size 512 \
  --epochs 30
```

### Multi-Granularity Model (financial-data style)
Multi-granularity fusion (combining e.g. 5m / 1h / 1d candles)
applies most naturally to financial / market data where multiple
fixed cadences are meaningful. The framework supports it on any
backend, but the granularity strings (`5m 1h 1d`) are a market-data
convention:
```bash
python3 train.py \
  --product btc_eur_5m \
  --model MultiGranularityAttention \
  --use-multi-granularity \
  --granularities 5m 1h 1d \
  --epochs 100
```

### YAML-Based Experiments
```bash
python3 experiments/experiment_runner.py \
  --config experiments/bugfix_validation.yaml
```

---

## Paper Reproduction

The framework reproduces the prioritized-sampling claim from the JINT paper
(Mahé et al., simulated Heron USV) on the corresponding archived dataset.

5-fold × 5-seed cross-validation, single-step RMSE on `v_lin, v_lat,
v_rot`, every run from scratch (corrected in v6; the v0.2.0 figures
included the timestamp as a target, and the v0.2.0 and v0.3.0 figures
let folds 2-5 start from the earlier folds' models, see the errata in
the report):

| Scheme | mean ± std (n=25) | vs uniform | Paper |
|---|---:|---:|---:|
| uniform | 0.0950 ± 0.0049 | — | 0.066–0.082 |
| **PER** (warm-start) | **0.0856 ± 0.0032** | **−9.9%** | −9% to −17% |
| **GRAD** (∂L/∂ŷ) | **0.0894 ± 0.0034** | **−5.9%** | −15% to −21% |

Both beat the uniform baseline on every fold. PER's gain is at the lower
end of the paper's range; GRAD's is well short of it. Full setup, per-fold breakdown, and root-cause history are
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
@software{mahe_tsforecaster_2026,
  title   = {TSForecaster: Time-Series Forecasting Framework with Distributional Learning and Prioritized Sampling},
  author  = {Mah{\'e}, Antoine},
  year    = {2026},
  version = {0.3.1},
  url     = {https://github.com/AntoineMahe/TSForecaster},
  note    = {Reproduces the prioritized-sampling claim from Mah{\'e} et al. (JINT) on the simulated Heron USV dataset.}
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

**Status**: Experimental ⚠️ | **Version**: 0.3.1 | **Last Updated**: 2026-12-01

---

## ⚠️ Disclaimer

This software is provided "as-is" without warranty of any kind. It is a hobby project created for learning and experimentation. Users should:

- **Validate thoroughly** before any real-world use
- **Not rely on performance claims** without independent testing
- **Expect bugs, incomplete features, and breaking changes**
- **Not use for critical applications** without extensive validation

The author(s) make no claims about correctness, performance, or suitability for any purpose.
