# Data Layer & Training Pipeline - Multivariate Prediction Design Review

## Current Limitations

### 1. Single-Output Only
**Problem**: Current implementation forces **single column prediction**:
```python
# data_pipeline.py line 163
y = np.zeros((num_samples, forecast_horizon, 1))  # HARDCODED to 1 output

# data_pipeline.py line 170-173
y[i] = data[
    i + sequence_length:i + sequence_length + forecast_horizon,
    target_column_idx:target_column_idx + 1  # ONLY ONE COLUMN
]
```

**Impact**:
- Cannot predict multiple state variables simultaneously
- Cannot predict all velocities in a dynamic system
- Incompatible with multi-output use cases from original toolbox

### 2. Unclear User Interface
**Problem**: `target_column: str = 'close'` suggests single output only

**User confusion**:
- "What if I want to predict all 7 velocities?"
- "How do I predict positions AND velocities?"
- "Can I predict a subset of features?"

### 3. Model Output Dimension Mismatch
**Problem**: Models currently created with `output_dim=1`:
```python
# train.py, tests, etc.
model = MLP(config, output_dim=1)  # HARDCODED
```

**Impact**:
- Model architecture fixed to single output
- Cannot adapt to multi-output scenarios

## Proposed Solution: Flexible Multi-Output Prediction

### Design Principles

1. **Default**: Predict ALL features (full state reconstruction)
2. **Flexible**: Allow single or multiple target selection
3. **Clear**: Explicit user configuration
4. **Compatible**: Works with existing single-output code

### Configuration Changes

#### Option 1: target_columns (List)
```python
@dataclass
class DataConfig:
    features: List[str] = field(default_factory=lambda: ['feature_0', ...])

    # NEW: List of columns to predict (None = all features)
    target_columns: Optional[List[str]] = None

    # DEPRECATED: target_column (keep for backward compatibility)
    target_column: Optional[str] = None
```

**Usage**:
```python
# Predict all features (default)
config.data.target_columns = None  # Predicts all 14 features

# Predict single feature (backward compatible)
config.data.target_columns = ['close']  # Predicts only 'close'

# Predict subset of features
config.data.target_columns = ['vel_x', 'vel_y', 'vel_z']  # Predicts 3 velocities

# Predict all state variables (exclude commands)
config.data.target_columns = ['vel_x', 'vel_y', 'vel_z', 'vel_roll', ...]  # 7 velocities
```

#### Option 2: Explicit Input/Output Split
```python
@dataclass
class DataConfig:
    # All available features
    features: List[str] = field(default_factory=lambda: ['feature_0', ...])

    # Input features (default: all features)
    input_features: Optional[List[str]] = None

    # Output features (default: all features)
    output_features: Optional[List[str]] = None
```

**Usage**:
```python
# Predict all from all (autoregressive)
config.data.input_features = None   # Uses all
config.data.output_features = None  # Predicts all

# Predict states from states + commands
config.data.input_features = ['vel_x', ..., 'cmd_w']  # 14 inputs
config.data.output_features = ['vel_x', ..., 'vel_w']  # 7 outputs (only velocities)

# Predict single output
config.data.output_features = ['close']  # 1 output
```

### Implementation Changes

#### 1. DataPipeline - Flexible Window Creation

```python
def create_windows(
    self,
    data: np.ndarray,
    target_indices: List[int]  # Changed from single int
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Create sliding windows for time-series forecasting.

    Args:
        data: Normalized data array (timesteps, features)
        target_indices: Indices of target columns to predict

    Returns:
        Tuple of (X, y) where:
            X: (num_windows, sequence_length, num_input_features)
            y: (num_windows, forecast_horizon, num_output_features)
    """
    sequence_length = self.config.data.sequence_length
    forecast_horizon = self.config.data.forecast_horizon

    num_samples = len(data) - sequence_length - forecast_horizon + 1
    num_outputs = len(target_indices)  # FLEXIBLE OUTPUT SIZE

    X = np.zeros((num_samples, sequence_length, data.shape[1]))
    y = np.zeros((num_samples, forecast_horizon, num_outputs))  # MULTIVARIATE

    for i in range(num_samples):
        # Input window (all features)
        X[i] = data[i:i + sequence_length]

        # Target window (selected features)
        y[i] = data[
            i + sequence_length:i + sequence_length + forecast_horizon,
            target_indices  # Multiple columns
        ]

    self.logger.info(
        f"Created windows: X={X.shape}, y={y.shape} "
        f"(inputs={data.shape[1]}, outputs={num_outputs})"
    )

    return X, y
```

#### 2. Config - Target Resolution Logic

```python
class DataConfig:
    def get_target_indices(self) -> List[int]:
        """
        Get indices of target columns to predict.

        Returns:
            List of column indices to predict

        Default behavior: Predict ALL features
        """
        # Backward compatibility: single target_column
        if self.target_column is not None and self.target_columns is None:
            return [self.features.index(self.target_column)]

        # Explicit target_columns list
        if self.target_columns is not None:
            return [self.features.index(col) for col in self.target_columns]

        # Default: predict all features
        return list(range(len(self.features)))

    def get_num_outputs(self) -> int:
        """Get number of output features."""
        return len(self.get_target_indices())
```

#### 3. Model Creation - Dynamic Output Dimension

```python
# In train.py, trainer.py, etc.
def create_model(config):
    """Create model with correct output dimension."""
    output_dim = config.data.get_num_outputs()  # DYNAMIC

    if config.model.model_type == 'MLP':
        return MLP(config, output_dim=output_dim)
    elif config.model.model_type == 'LSTM':
        return LSTM(config, output_dim=output_dim)
    # ...
```

#### 4. Command-Line Arguments

```python
# config.py - parse_args()
data_group.add_argument(
    '--target-columns',
    type=str,
    nargs='*',  # Accept multiple values
    default=None,
    help='Columns to predict (default: all features). '
         'Examples: --target-columns close  OR  '
         '--target-columns vel_x vel_y vel_z'
)

# Backward compatibility
data_group.add_argument(
    '--target-column',
    type=str,
    default=None,
    help='Single column to predict (deprecated, use --target-columns)'
)
```

### Use Cases & Examples

#### Use Case 1: Financial Data (Single Output - Backward Compatible)

```python
config = DataConfig(
    features=['open', 'high', 'low', 'close', 'volume'],
    target_columns=['close'],  # Predict only close price
)
# Output shape: (batch, forecast_horizon, 1)
```

```bash
python3 train.py --product btc_eur_5m --target-columns close
```

#### Use Case 2: Dynamic System (Predict All States)

```python
config = DataConfig(
    features=[
        'vel_x', 'vel_y', 'vel_z', 'vel_roll', 'vel_pitch', 'vel_yaw', 'vel_w',
        'cmd_x', 'cmd_y', 'cmd_z', 'cmd_roll', 'cmd_pitch', 'cmd_yaw', 'cmd_w'
    ],
    target_columns=None,  # Predict ALL 14 features (default)
)
# Output shape: (batch, forecast_horizon, 14)
```

```bash
python3 train.py --product drone_dynamics --source-type hdf5
# Predicts all features by default
```

#### Use Case 3: Dynamic System (Predict States Only, Use Commands as Input)

```python
config = DataConfig(
    features=[
        'vel_x', 'vel_y', 'vel_z', 'vel_roll', 'vel_pitch', 'vel_yaw', 'vel_w',
        'cmd_x', 'cmd_y', 'cmd_z', 'cmd_roll', 'cmd_pitch', 'cmd_yaw', 'cmd_w'
    ],
    target_columns=[  # Predict only velocities (7 outputs)
        'vel_x', 'vel_y', 'vel_z',
        'vel_roll', 'vel_pitch', 'vel_yaw', 'vel_w'
    ],
)
# Input: All 14 features
# Output: Only 7 velocity features
```

```bash
python3 train.py --product drone_dynamics --source-type hdf5 \
  --target-columns vel_x vel_y vel_z vel_roll vel_pitch vel_yaw vel_w
```

#### Use Case 4: Robot Manipulator (Predict Positions from All)

```python
config = DataConfig(
    features=[
        'joint1_pos', 'joint1_vel', 'joint1_torque',
        'joint2_pos', 'joint2_vel', 'joint2_torque',
        # ... up to joint6
    ],
    target_columns=[  # Predict only positions (6 outputs)
        'joint1_pos', 'joint2_pos', 'joint3_pos',
        'joint4_pos', 'joint5_pos', 'joint6_pos'
    ],
)
# Input: 18 features (pos/vel/torque for 6 joints)
# Output: 6 features (only positions)
```

### Migration Path

#### Backward Compatibility

1. **Existing code with `target_column='close'`**:
   - Continues to work
   - Internally converted to `target_columns=['close']`
   - Single output: shape (batch, horizon, 1)

2. **New code with `target_columns=None`**:
   - Predicts all features
   - Multi-output: shape (batch, horizon, num_features)

#### Deprecation Strategy

1. **Phase 1 (Current)**: Support both `target_column` and `target_columns`
2. **Phase 2 (Future)**: Deprecation warning for `target_column`
3. **Phase 3 (Later)**: Remove `target_column`

### Loss Function Considerations

#### Single Output (Current)
```python
loss = tf.reduce_mean(tf.square(y_true - y_pred))  # MSE for 1 output
```

#### Multi-Output (New)
```python
# Option 1: Mean across all outputs (treats all equally)
loss = tf.reduce_mean(tf.square(y_true - y_pred))  # Works for any output dim

# Option 2: Per-output weighting (future enhancement)
loss = tf.reduce_sum(output_weights * tf.square(y_true - y_pred), axis=-1)
```

**Default**: Treat all outputs equally (simple mean)

### Advantages

1. **Flexibility**: Single or multiple outputs
2. **Clarity**: Explicit target selection
3. **Default Behavior**: Predict everything (most general)
4. **Backward Compatible**: Existing code still works
5. **Domain Agnostic**: Works for finance, dynamics, robotics, etc.

### Implementation Priority

**Phase 1** (Essential):
- [ ] Add `target_columns: Optional[List[str]]` to DataConfig
- [ ] Add `get_target_indices()` method
- [ ] Update `create_windows()` for multivariate output
- [ ] Update model creation to use `config.data.get_num_outputs()`
- [ ] Add command-line arg `--target-columns`

**Phase 2** (Enhancement):
- [ ] Add `input_features` / `output_features` split (optional)
- [ ] Per-output loss weighting
- [ ] Better error messages for mismatched configs

**Phase 3** (Documentation):
- [ ] Update DATA_FORMAT.md with multivariate examples
- [ ] Add tests for multivariate prediction
- [ ] Migration guide for existing users

### Testing Strategy

```python
def test_single_output_backward_compatible():
    """Test that single output still works (backward compatibility)."""
    config.data.target_column = 'close'
    assert config.data.get_num_outputs() == 1

def test_multivariate_output_all_features():
    """Test predicting all features."""
    config.data.features = ['f0', 'f1', 'f2', 'f3', 'f4']
    config.data.target_columns = None  # Predict all
    assert config.data.get_num_outputs() == 5

def test_multivariate_output_subset():
    """Test predicting subset of features."""
    config.data.features = ['vel_x', 'vel_y', 'cmd_x', 'cmd_y']
    config.data.target_columns = ['vel_x', 'vel_y']  # Only velocities
    assert config.data.get_num_outputs() == 2
```

## Recommendation

**Implement Phase 1** with:
- `target_columns: Optional[List[str]] = None` (default: predict all)
- Keep `target_column: Optional[str]` for backward compatibility
- Update pipeline, models, and tests
- Clear documentation on the new behavior

This provides maximum flexibility while maintaining backward compatibility.
