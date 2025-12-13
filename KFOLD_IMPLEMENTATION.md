# K-Fold Cross-Validation Implementation

## Overview

Implemented k-fold cross-validation for the Forcast time-series forecasting framework, following the approach from the original Deep-Model-Identification-Toolbox. This provides robust model evaluation across multiple data splits while maintaining chronological ordering critical for time-series data.

## Implementation Date

2025-12-13

## Files Created

1. **`kfold.py`** - Core k-fold cross-validation utilities
   - `KFoldSplitter`: Two-stage fold splitting for time-series data
   - `KFoldResults`: Results aggregation and statistics across folds
   - 18 unit tests passing (100% pass rate)

2. **`train_kfold.py`** - K-fold training orchestrator script
   - Single fold configuration support
   - Exhaustive k-fold CV (all fold combinations)
   - Compatible with all training schemes (Uniform, PER, GRAD)
   - Automatic results aggregation and summary statistics

3. **`tests/test_kfold.py`** - Comprehensive unit tests
   - Tests for KFoldSplitter initialization and validation
   - Tests for array and DataFrame splitting
   - Tests for chronological ordering preservation
   - Tests for KFoldResults aggregation and statistics

## Files Modified

1. **`config.py`** - Added k-fold configuration parameters
   - `use_kfold`: Enable k-fold cross-validation
   - `n_folds`: Number of folds (default: 5)
   - `test_idx`: Test fold index (default: 4)
   - `val_idx`: Validation fold index (default: 3)
   - `run_all_folds`: Run all fold combinations

2. **`data_pipeline.py`** - Integrated k-fold splitting
   - Modified `load_data_from_db()` to support fold indices
   - Modified `build_datasets()` to pass fold parameters
   - Automatic switching between ratio-based and k-fold splitting

3. **`CLAUDE.md`** - Updated documentation
   - Added K-Fold Cross-Validation section
   - Usage examples with all training schemes
   - Parameter documentation
   - Output format documentation

## Two-Stage Splitting Strategy

Following the original Deep-Model-Identification-Toolbox implementation:

1. **Stage 1**: Split entire dataset into k folds
2. **Select Test Fold**: Choose test fold at index `test_idx`
3. **Stage 2**: Concatenate remaining (k-1) folds and re-split
4. **Select Validation Fold**: Choose validation fold at index `val_idx` from re-split
5. **Training Set**: All remaining folds

### Example (5-fold CV, test_idx=4, val_idx=3)

```
Original: [Fold0, Fold1, Fold2, Fold3, Fold4]

Stage 1: Test = Fold4
Remaining: [Fold0, Fold1, Fold2, Fold3]

Stage 2: Re-split remaining into 4 folds
Validation = Fold3 (from re-split)

Training = [Fold0, Fold1, Fold2]
```

**Key Property**: Chronological ordering preserved within each fold.

## Usage Examples

### Basic K-Fold Training

```bash
docker compose exec tsforecastertraining python3 train_kfold.py \
  --product btc_eur_5m \
  --model MLP \
  --use-kfold \
  --n-folds 5 \
  --test-idx 4 \
  --val-idx 3 \
  --epochs 50
```

### Exhaustive K-Fold CV

Run all k×(k-1) fold combinations (e.g., 5×4 = 20 combinations for 5-fold):

```bash
docker compose exec tsforecastertraining python3 train_kfold.py \
  --product btc_eur_5m \
  --model LSTM \
  --use-kfold \
  --n-folds 5 \
  --run-all-folds \
  --epochs 100
```

### K-Fold with Advanced Training Schemes

**PER (Prioritized Experience Replay):**

```bash
docker compose exec tsforecastertraining python3 train_kfold.py \
  --product btc_eur_5m \
  --model CNN \
  --use-kfold \
  --n-folds 5 \
  --run-all-folds \
  --training-scheme per \
  --per-alpha 0.6 \
  --per-beta 0.4 \
  --epochs 50
```

**GRAD (Gradient-Based Sampling):**

```bash
docker compose exec tsforecastertraining python3 train_kfold.py \
  --product btc_eur_5m \
  --model GRU \
  --use-kfold \
  --n-folds 5 \
  --test-idx 4 \
  --val-idx 3 \
  --training-scheme grad \
  --superbatch-size 256 \
  --batch-size 64 \
  --epochs 100
```

## Output Files

### Individual Fold Logs

```
logs/MLP_btc_eur_5m_20251213_143022_fold0.log
logs/MLP_btc_eur_5m_20251213_143022_fold1.log
...
```

### Aggregated Results

```json
{
  "summary": {
    "n_folds": 5,
    "test_loss_mean": 0.0523,
    "test_loss_std": 0.0087,
    "test_mae_mean": 0.0342,
    "test_mae_std": 0.0051,
    "val_loss_mean": 0.0487,
    "val_loss_std": 0.0072,
    "val_mae_mean": 0.0312,
    "val_mae_std": 0.0045
  },
  "fold_results": [
    {
      "fold_number": 0,
      "test_idx": 4,
      "val_idx": 3,
      "test_loss": 0.0515,
      "test_mae": 0.0338,
      "val_loss": 0.0487,
      "val_mae": 0.0312,
      "best_val_loss": 0.0465
    },
    ...
  ]
}
```

## API Reference

### KFoldSplitter

```python
from kfold import KFoldSplitter

splitter = KFoldSplitter(
    n_folds=5,      # Number of folds
    test_idx=4,     # Test fold index (0 to n_folds-1)
    val_idx=3       # Validation fold index (0 to n_folds-2)
)

# Split numpy array
train, val, test = splitter.split_array(data)

# Split pandas DataFrame
train_df, val_df, test_df = splitter.split_dataframe(df)

# Get all fold combinations
combinations = splitter.get_all_fold_combinations()  # [(0,0), (0,1), ..., (4,3)]
```

### KFoldResults

```python
from kfold import KFoldResults

results = KFoldResults(n_folds=5)

# Add fold result
results.add_fold_result(
    fold_number=0,
    test_loss=0.5,
    test_mae=0.3,
    val_loss=0.4,
    val_mae=0.25,
    test_idx=4,
    val_idx=3,
    additional_metrics={'rmse': 0.45}  # Optional
)

# Get summary statistics
summary = results.get_summary_statistics()

# Get best fold
best_fold = results.get_best_fold(metric='test_loss')

# Save to file
results.save_results('results/kfold_results.json')
```

## Testing

All tests pass:

```bash
source venv/bin/activate
python3 tests/test_kfold.py -v

# Results:
# Ran 18 tests in 0.006s
# OK
```

### Test Coverage

- ✅ Initialization and parameter validation
- ✅ Array and DataFrame splitting
- ✅ Shape preservation and no-overlap guarantees
- ✅ Chronological ordering preservation
- ✅ Size ratio verification
- ✅ Fold combination generation
- ✅ Results aggregation and statistics
- ✅ File I/O for results

## Compatibility

- **Models**: All 8 models (MLP, CNN, MHCNN, RNN, LSTM, GRU, Attention, MultiHeadAttention)
- **Training Schemes**: Uniform, PER, GRAD (Co-teaching not yet implemented)
- **Data Sources**: All sources (PostgreSQL, synthetic, CSV, HDF5)
- **Python Version**: 3.12.3+
- **TensorFlow Version**: 2.15.0+

## Key Features

1. **Chronological Ordering**: Maintains temporal structure within folds
2. **Two-Stage Splitting**: Mimics original toolbox implementation
3. **Exhaustive Evaluation**: Optional all-fold-combinations mode
4. **Training Scheme Agnostic**: Works with Uniform, PER, and GRAD
5. **Automatic Aggregation**: Mean ± std statistics across folds
6. **Reproducibility**: Per-fold random seeds for consistency
7. **Memory Efficient**: Clears TensorFlow session between folds

## Differences from Original Toolbox

1. **TensorFlow 2.x**: Uses `tf.keras` instead of TF1 placeholders
2. **Eager Execution**: No `sess.run()` calls
3. **Pandas Integration**: Direct DataFrame support
4. **JSON Output**: Modern result serialization
5. **Type Hints**: Full type annotations throughout

## Future Enhancements

Potential improvements for future iterations:

- [ ] Multi-step trajectory evaluation per fold
- [ ] Parallel fold training (if multiple GPUs available)
- [ ] Resume from failed fold
- [ ] Fold-specific hyperparameter tuning
- [ ] Visualization of fold results (boxplots, distribution plots)
- [ ] Support for stratified k-fold (if class labels available)
- [ ] Integration with MLflow or Weights & Biases tracking

## References

- Original Implementation: `/home/nol/Workspace/Deep-Model-Identification-Toolbox/networks/readers.py:183-209`
- Original Settings: `/home/nol/Workspace/Deep-Model-Identification-Toolbox/networks/settings.py:35-40,110-115`
- Original Training: `/home/nol/Workspace/Deep-Model-Identification-Toolbox/networks/train.py:340-357`
- TensorFlow Time Series Tutorial: https://www.tensorflow.org/tutorials/structured_data/time_series
