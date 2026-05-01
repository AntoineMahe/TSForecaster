# Example Configuration Files

This directory contains example YAML configuration files for various TSForecaster use cases.

## Quick Start

```bash
# Train with a configuration file
docker exec tsforecaster_training python train.py \
  --config example_configs/csv_basic.yaml

# Or for local execution
python train.py --config example_configs/csv_basic.yaml
```

## Available Configurations

### Basic Configurations

| File | Description | Model | Data Source | Training Scheme |
|------|-------------|-------|-------------|-----------------|
| `csv_basic.yaml` | Simple single-step forecasting | LSTM | CSV | Uniform |
| `synthetic_testing.yaml` | Testing with synthetic data | TransformerDecoder | Synthetic | Uniform |

### Advanced Configurations

| File | Description | Model | Data Source | Training Scheme |
|------|-------------|-------|-------------|-----------------|
| `csv_multivariate.yaml` | Multi-feature multi-step forecasting | MultiHeadAttention | CSV | Uniform |
| `kfold_per.yaml` | K-fold CV with prioritized sampling | CNN | CSV | PER |
| `grad_informer.yaml` | Long-sequence with gradient sampling | Informer | CSV | GRAD |
| `hdf5_advanced.yaml` | Large dataset handling | GRU | HDF5 | Uniform |

## Configuration Structure

All configuration files follow this structure:

```yaml
data:
  source_type: csv | hdf5 | synthetic | postgres
  data_dir: /path/to/data
  product: dataset_name
  features: [list, of, feature, names]
  target_columns: [features, to, predict]
  sequence_length: int
  forecast_horizon: int
  use_kfold: bool
  # ... splitting parameters

model:
  model_type: MLP | CNN | LSTM | GRU | Attention | MultiHeadAttention | Informer | TransformerDecoder
  hidden_units: [layer, sizes]
  dropout_rate: float
  # ... model-specific parameters

training:
  epochs: int
  batch_size: int
  learning_rate: float
  training_scheme: uniform | per | grad
  # ... training scheme parameters
```

## Customizing Configurations

### 1. CSV Data Source

Update these fields:
```yaml
data:
  data_dir: /app/data/csv  # Your data directory
  product: mydata          # Your CSV filename (without .csv)
  features: [col1, col2]   # Column names from your CSV
```

### 2. Model Selection

Available models:
- **MLP**: Multi-Layer Perceptron (feed-forward)
- **CNN**: Convolutional Neural Network
- **MHCNN**: Multi-Head CNN (parallel convolutions)
- **RNN**: Recurrent Neural Network
- **LSTM**: Long Short-Term Memory
- **GRU**: Gated Recurrent Unit
- **Attention**: Single-head attention
- **MultiHeadAttention**: Multi-head attention
- **Informer**: Encoder-decoder for long sequences
- **TransformerDecoder**: Decoder-only transformer

### 3. Training Schemes

**Uniform (Default)**:
```yaml
training:
  training_scheme: uniform
```

**PER (Prioritized Experience Replay)**:
```yaml
training:
  training_scheme: per
  per_alpha: 0.6
  per_beta: 0.4
  per_epsilon: 1e-6
```

**GRAD (Gradient-Based Sampling)**:
```yaml
training:
  training_scheme: grad
  superbatch_size: 256  # Must be > batch_size
```

### 4. K-Fold Cross-Validation

```yaml
data:
  use_kfold: true
  n_folds: 5
  test_idx: 4
  val_idx: 3
```

Run all folds:
```bash
python train_kfold.py --config example_configs/kfold_per.yaml --run-all-folds
```

## Overriding Configuration via CLI

You can override config file parameters via command line:

```bash
python train.py \
  --config example_configs/csv_basic.yaml \
  --epochs 100 \               # Override epochs
  --batch-size 64 \            # Override batch size
  --learning-rate 0.0005       # Override learning rate
```

## Creating Your Own Configuration

1. Copy an example that's closest to your use case:
   ```bash
   cp example_configs/csv_basic.yaml my_config.yaml
   ```

2. Edit the file to match your data and requirements

3. Validate configuration (optional):
   ```bash
   python tools/validate_config.py my_config.yaml
   ```

4. Train:
   ```bash
   python train.py --config my_config.yaml
   ```

## See Also

- **USER_DATA_GUIDE.md**: Comprehensive guide for using your own data
- **CLAUDE.md**: Development workflow and architecture
- **data_sources.py**: Data source implementations
- **config.py**: Configuration schema reference
