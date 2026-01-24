# BUG-002: Aggressive Mean Pooling Destroys Temporal Information

**Status**: ✅ FIXED
**Branch**: `fix/mean-pooling` (based on `fix/multistep-prediction`)
**Severity**: CRITICAL
**Date Fixed**: 2026-01-19

---

## Problem Description

The AttentionHead layer used aggressive mean pooling to aggregate attended sequences, reducing 120 timesteps to a single vector. This destroyed all temporal trajectory information, making the model unable to distinguish between increasing vs decreasing trends or to weight recent observations more heavily than distant ones.

### Code Location
`models/multi_granularity_attention.py` line 281 (before fix)

### Buggy Code
```python
# Aggregate across sequence (mean pooling)
aggregated = tf.reduce_mean(attended, axis=1)  # (batch, seq_len, dim) → (batch, dim)
```

###  Impact
- **Temporal trajectories lost**: Increasing and decreasing sequences produced identical outputs (diff=0.00)
- **No recency bias**: Recent events had same weight as distant past
- **Context collapse**: 120 timesteps of rich temporal information → single averaged vector
- Combined with BUG-001, led to constant predictions in phase2_3h_h5 model

---

## Root Cause

Time series forecasting fundamentally requires understanding:
1. **Recent values** - What just happened (most predictive)
2. **Temporal trajectory** - Is it increasing/decreasing/stable?
3. **Overall context** - What's the typical range/behavior?

Pure mean pooling only captures #3, completely losing #1 and #2.

---

## Solution

Implemented **hybrid aggregation** that combines:
- **Last timestep** (recency): Most recent observation
- **Mean context** (overall trend): Average behavior across sequence

### Implementation

**Modified aggregation in AttentionHead.call() (lines 280-288):**
```python
# Aggregate across sequence - HYBRID APPROACH
# Combine last timestep (recency) with mean (overall context)
# This preserves temporal trajectory information while maintaining context
last_step = attended[:, -1, :]  # (batch, attention_dim) - most recent timestep
mean_context = tf.reduce_mean(attended, axis=1)  # (batch, attention_dim) - overall trend
aggregated = tf.concat([last_step, mean_context], axis=-1)  # (batch, 2*attention_dim)

# Output projection - now projects from doubled dimension back to attention_dim
output = self.output_dense(aggregated)  # (batch, attention_dim)
```

**Key design choices:**
- Concatenate instead of add → preserves both signals independently
- Output projection maintains same output dimension → no downstream changes needed
- Parameter overhead minimal: output_dense handles 2*attention_dim → attention_dim projection

### Why This Approach?

**Alternatives considered:**
1. **Learnable temporal attention** - More expressive but adds parameters and complexity
2. **Only use last timestep** - Loses overall context
3. **Weighted recency decay** - Hard to tune, less interpretable

**Chosen solution (hybrid pooling):**
- ✅ Simple and interpretable
- ✅ Preserves both recent and contextual information
- ✅ Minimal parameter overhead
- ✅ Standard technique in NLP (CLS token + pooling)

---

## Testing

### Tests Created
**File**: `tests/test_attention_pooling.py`

1. **test_pooling_preserves_last_timestep**
   Verifies output responds to last timestep signal
   **Result**: PASS (output magnitude > 0.01)

2. **test_pooling_distinguishes_temporal_trajectories**
   Increasing vs decreasing sequences should differ
   **Before fix**: diff = 0.00 (FAIL)
   **After fix**: diff > 2.0 (PASS)

3. **test_pooling_responds_to_recent_changes**
   Different temporal patterns produce different outputs
   **Before fix**: recent spike = old spike (FAIL)
   **After fix**: diff > 0.05 (PASS)

4. **test_output_shape_unchanged**
   Output shapes remain correct
   **Result**: PASS (batch, attention_dim)

5. **test_aggregation_is_learnable**
   Different inputs → different outputs
   **Result**: PASS (diff > 0.5)

6. **test_attention_heads_produce_diverse_outputs**
   Multiple heads capture different information
   **Result**: PASS

### Regression Testing
- BUG-001 tests: 5/5 still PASS ✅
- Combined test suite: 11/11 PASS ✅

---

## Expected Improvements

With this fix, the model can now:
- Distinguish increasing vs decreasing trends
- Weight recent observations appropriately
- Preserve temporal trajectory information through the attention mechanism

**Quantitative improvements** (once all bugs fixed):
- Model can learn from temporal patterns (not just means)
- Predictions will reflect recent market movements
- Essential for avoiding mean collapse in multi-step forecasting

---

## Files Modified

- `models/multi_granularity_attention.py` - Hybrid aggregation in AttentionHead
- `tests/test_attention_pooling.py` - New test file (6 tests)

---

## Related Bugs

This bug compounds with:
- **BUG-001**: Multi-step prediction (now fixed) - Both bugs together caused identical predictions across all dimensions
- **BUG-006**: Insufficient regularization - Without regularization, model can still collapse to mean

Fixing BUG-001 + BUG-002 together provides the architectural foundation for meaningful multi-step temporal forecasting.

---

## Migration Notes

**No breaking changes**: Output shapes unchanged, API identical.

Models trained before this fix:
- Have only mean-pooled features (no last-step information)
- Cannot distinguish temporal trajectories
- Should be retrained to benefit from fix

Models trained after this fix:
- Have enhanced temporal awareness
- Can learn recency patterns
- Will benefit from richer feature representations

**Recommendation**: Retrain all multi-granularity attention models after merging this fix.

---

## Architectural Insight

This fix addresses a fundamental design flaw common in sequence models: assuming that average behavior is sufficient for prediction. In time series forecasting, **recent history is often more predictive than distant history**, and **trajectory matters as much as level**.

The hybrid approach (last + mean) is inspired by BERT's [CLS] token + pooling strategy in NLP, adapted for time series where temporal ordering is crucial.
