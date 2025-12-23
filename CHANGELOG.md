# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.0] - 2025-12-23

### Added
- **Distributional Forecasting**: Quantile regression with configurable quantiles (default: [0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95])
- **Quantile Crossing Penalty**: Prevents invalid predictions where lower quantiles exceed higher quantiles
- **GRAD Training Optimization**: Loss-based sampling provides 58.6x speedup on CPU (150-250x expected on GPU)
- **Multi-Granularity Support**: New MultiGranularityAttention model for multi-scale time series
- **Enhanced Visualizations**: Quantile diagnostics, calibration plots, and comprehensive HTML reports
- **Experiment Framework**: YAML-based experiment configuration with checkpoint/resume capability
- **New Models**: Informer (long-sequence), TransformerDecoder (GPT-style), Multi-head CNN
- **K-Fold Cross-Validation**: Two-stage splitting with exhaustive evaluation support
- **Pre-commit Hooks**: Automated code formatting (ruff) and secrets detection
- **Comprehensive Testing**: 242 unit tests with 99.6% pass rate

### Changed
- Migrated from TensorFlow 1.x to TensorFlow 2.x
- Improved Docker setup with NVIDIA GPU support
- Enhanced data pipeline with PostgreSQL integration via timeseriesdb package
- Updated visualization system with two-tier approach (real-time + post-training)

### Fixed
- Quantile loss edge case for single-quantile predictions
- TensorFlow 2.x tensor indexing compatibility
- Quantile regression test expectations (pinball loss asymmetry)

### Performance
- GRAD training: 58.6x speedup on CPU (gradient-based → loss-based)
- Efficient batched operations for distributional models
- Optimized multi-granularity data loading

### Dependencies
- TensorFlow >= 2.15.0
- Keras >= 3.0.0
- Python 3.12+
- PostgreSQL (via timeseriesdb package)
- NVIDIA GPU support (optional but recommended)

### Documentation
- Comprehensive CLAUDE.md project guide
- Visualization README with examples
- Pre-commit hooks guide
- Experiment framework documentation

---

## [0.0.1] - Initial Release (pre-migration)

### Added
- Basic TensorFlow 1.x implementation
- MLP, CNN, RNN, LSTM, GRU models
- Uniform training scheme
- Basic visualization

---

[Unreleased]: https://github.com/yourusername/TSForecaster/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/yourusername/TSForecaster/releases/tag/v0.1.0
