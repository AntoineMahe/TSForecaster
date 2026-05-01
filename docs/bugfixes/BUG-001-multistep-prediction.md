# BUG-001: Multi-Step Prediction Uses Identical Input

**Status**: ✅ FIXED
**Branch**: `fix/multistep-prediction`
**Severity**: CRITICAL
**Date Fixed**: 2026-01-19

---

## Problem Description

The MultiGranularityAttention model's multi-step forecasting produced identical predictions for all future timesteps (horizon=1, horizon=2, ..., horizon=5) because the same input features were passed to the output layer for each step.

### Code Location
`models/multi_granularity_attention.py` lines 152-155 (before fix)

### Buggy Code
```python
for h in range(self.forecast_horizon):
    # Apply quantile head - outputs (batch, output_dim, n_quantiles)
    step_pred = self.output_layer(x, training=training)  # ← x is IDENTICAL!
    all_predictions.append(step_pred)
```

### Impact
- All 5 forecast steps predicted identical distributions
- No temporal progression in predictions
- Model fundamentally broken for multi-step forecasting
- Phase2_3h_h5 predictions collapsed to constant value ($2865) due to this bug combined with other issues

---

## Root Cause

Multi-step forecasting requires the model to distinguish between "predict 1 step ahead" vs "predict 5 steps ahead". Without step-specific information, the model has no way to know which horizon step it's predicting, so all steps converge to the same value during training.

---

## Solution

Added **positional embeddings** - learnable vectors that uniquely identify each forecast horizon step.

### Implementation

**1. Added position embeddings in `__init__` (lines 88-96):**
```python
# Position embeddings for multi-step forecasting
# Each forecast horizon step gets a unique learnable embedding
self.position_embeddings = self.add_weight(
    name='position_embeddings',
    shape=(forecast_horizon, hidden_units[-1]),
    initializer='glorot_uniform',
    trainable=True
)
```

**2. Modified distributional prediction loop (lines 162-168):**
```python
for h in range(self.forecast_horizon):
    # Add position embedding to make input step-specific
    x_h = x + self.position_embeddings[h]  # ← Now different for each h!

    # Apply quantile head - outputs (batch, output_dim, n_quantiles)
    step_pred = self.output_layer(x_h, training=training)
    all_predictions.append(step_pred)
```

**3. Updated point estimate mode for consistency (lines 175-189):**
```python
# Point estimate - changed output layer to produce single-step predictions
self.output_layer = tf.keras.layers.Dense(
    output_dim,  # Was: forecast_horizon * output_dim
    activation=None,
    name='point_output'
)

# In call(): apply position embeddings per step
for h in range(self.forecast_horizon):
    x_h = x + self.position_embeddings[h]
    step_pred = self.output_layer(x_h, training=training)
    all_predictions.append(step_pred)
```

### Why Positional Encoding?

**Alternatives considered:**
1. **Independent output heads per step** - More parameters, harder to train
2. **Concat horizon index as feature** - Less expressive
3. **Recurrent generation** - Slower, error accumulation

**Chosen solution (positional embeddings):**
- ✅ Parameter efficient (only `forecast_horizon * hidden_dim` extra params)
- ✅ Learnable - model can learn what makes step 1 vs step 5 different
- ✅ Consistent with transformer architectures (standard technique)
- ✅ Fast - no sequential dependencies

---

## Testing

### Tests Created
**File**: `tests/test_multistep_prediction.py`

1. **test_predictions_differ_across_horizon_distributional**
   Verifies that step 1 and step 5 predictions have mean difference > 0.01
   **Before fix**: mean_diff = 0.000000 (FAIL)
   **After fix**: mean_diff > 0.01 (PASS)

2. **test_predictions_differ_across_horizon_point_estimate**
   Same test for point estimate mode
   **Before fix**: mean_diff = 0.000749 (FAIL)
   **After fix**: mean_diff > 0.01 (PASS)

3. **test_position_embeddings_exist_and_trainable**
   Verifies position_embeddings in model.trainable_weights
   **Before fix**: FAIL (not found)
   **After fix**: PASS

4. **test_prediction_shapes_unchanged**
   Ensures output shapes remain correct
   **Result**: PASS (both before and after)

5. **test_predictions_vary_with_different_inputs**
   Sanity check that model responds to input changes
   **Result**: PASS

### Regression Testing
Ran full test suite (`run_unit_tests.py`) - all existing tests pass, no regressions introduced.

---

## Expected Improvements

With this fix, the model can now:
- Learn temporal progression (near-term vs far-term predictions)
- Produce diverse predictions across forecast horizon
- Properly utilize multi-step training data

**Quantitative targets** (once all bugs fixed):
- Prediction std: > 20 (currently ~0.8)
- Model MAE: < $10 (currently ~$50)
- Beat persistence baseline (currently 23x worse)

---

## Files Modified

- `models/multi_granularity_attention.py` - Added position embeddings
- `tests/test_multistep_prediction.py` - New test file (5 tests)

---

## Related Bugs

This bug compounds with:
- **BUG-002**: Aggressive mean pooling (loses temporal info in input)
- **BUG-006**: Insufficient regularization (allows overfitting to mean)

All three bugs together caused the phase2_3h_h5 mean collapse. This fix addresses the fundamental architecture flaw that makes multi-step forecasting possible.

---

## Migration Notes

**Breaking Change**: Point estimate mode now outputs different predictions per step (as intended).

Models trained before this fix:
- Will have identical predictions across all horizon steps
- Should be retrained to benefit from the fix
- Old checkpoints compatible (will load but won't have position embeddings)

Models trained after this fix:
- Will have position_embeddings weights in checkpoints
- Cannot be loaded into pre-fix model architecture (extra weights)

**Recommendation**: Retrain all multi-horizon models after merging this fix.
