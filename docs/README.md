# TSForecaster Documentation

Welcome to the TSForecaster documentation. This guide will help you navigate through all available documentation.

## Quick Navigation

### 🚀 Getting Started
- [Installation](getting-started/installation.md) - Setup and installation guide
- [Quick Start](getting-started/quickstart.md) - Basic usage examples
- [Docker Setup](getting-started/docker-setup.md) - Docker configuration

### 🎓 Tutorials & Reproduction
- [End-to-End Tutorial](../examples/tutorial.py) - Newcomer walkthrough on synthetic data: baseline → MLP → LSTM → Attention/quantile + fan chart, all using the real `Config` + `Trainer` framework path.
- [JINT Paper Reproduction](../experiments/paper_reproduction_jint/REPORT.md) - 5-fold × 5-seed reproduction of the JINT paper's prioritized-sampling claim (PER −15.6%, GRAD −13.7% vs uniform). Complete harness at `experiments/paper_reproduction_jint/`.
- [PER Training Example](../examples/train_with_per.py) - Standalone PER training script.
- [Distributional Visualization Example](../examples/distributional_visualization_example.py) - Fan chart + calibration plots from a quantile model.

### 📖 User Guide
- [Training Models](user-guide/training-models.md) - How to train models
- [Data Formats](user-guide/data-formats.md) - Supported data formats and requirements
- [Configuration](user-guide/configuration.md) - Configuration options and parameters
- [Visualization](user-guide/visualization.md) - Visualization system and reports

### 🔧 Technical Documentation
- [Architecture](technical/architecture.md) - System architecture overview
- [Models](technical/models.md) - Available model architectures
- [Training Schemes](technical/training-schemes.md) - Training algorithms and methods
- [Database](technical/database.md) - Database integration and schema

### 👩‍💻 Development
- [Contributing](development/contributing.md) - Development guidelines and workflow
- [Testing](development/testing.md) - Testing framework and best practices
- [AI Assistant](development/ai-assistant.md) - Guidelines for AI-assisted development

### 📚 Reference
- [API Reference](reference/api.md) - Complete API documentation
- [CLI Reference](reference/cli.md) - Command-line interface reference
- [Algorithms](reference/algorithms.md) - Algorithm sources and implementations
- [Bibliography](reference/bibliography.md) - Academic references and citations

## Project Overview

TSForecaster is an experimental time-series forecasting framework featuring:

- **13+ Model Architectures**: MLP, CNN, RNN/LSTM/GRU, Attention, Transformers
- **Distributional Forecasting**: Quantile regression with calibration metrics
- **Advanced Training Schemes**: Uniform, PER, GRAD sampling methods
- **Multi-Granularity Learning**: Combine multiple time scales
- **Comprehensive Evaluation**: K-fold cross-validation, calibration analysis
- **Production Infrastructure**: Docker + GPU, PostgreSQL integration

## Quick Links

- [Main README](../README.md) - Project overview and features
- [User Data Guide](../USER_DATA_GUIDE.md) - Using your own data
- [Changelog](../CHANGELOG.md) - Version history
- [Security Policy](../SECURITY.md) - Security guidelines

## Need Help?

- Check the [Getting Started](getting-started/) section for basic setup
- Browse the [User Guide](user-guide/) for usage instructions
- Consult the [Technical Documentation](technical/) for detailed information
- Review the [Development](development/) section for contributing

## Documentation Status

This documentation is actively maintained and updated. If you find any issues or have suggestions for improvement, please open an issue or submit a pull request.

Last updated: 2026-05-01 (v0.2.0 — JINT paper reproduction landed; see [CHANGELOG](../CHANGELOG.md) for the full release notes).
