# train.py Multi-Granularity Integration Test Plan

## Changes Made
1. Added MultiGranularityAttention import
2. Added auto-detection logic for when to use MultiGranularityDataPipeline
3. Added auto-detection of granularities from product name
4. Conditionally import and use MultiGranularityDataPipeline

## Potential Regressions

### High Risk
1. **TimeSeriesDataPipeline path broken**: Standard models (LSTM, CNN) might fail
2. **Import errors**: Conditional import could fail
3. **Config mutation**: Setting config.data.granularities might break things

### Medium Risk
1. **Auto-detection logic**: Could trigger wrong pipeline for edge cases
2. **Granularity detection**: Product name parsing might fail on unusual formats

### Low Risk
1. **MultiGranularityAttention specific**: New functionality only, shouldn't affect existing

## Test Matrix

### Test 1: Baseline - Standard Model (LSTM) with TimeSeriesDataPipeline
**Purpose**: Verify no regression in standard training path
```bash
python3 train.py \
  --model LSTM \
  --product btc_eur_5m \
  --epochs 2 \
  --batch-size 32 \
  --experiment-name test_lstm_baseline
```
**Expected**: Should use TimeSeriesDataPipeline, train successfully
**Risk**: HIGH - This is the most common use case

### Test 2: Standard Model (CNN) with TimeSeriesDataPipeline
**Purpose**: Verify another standard model type
```bash
python3 train.py \
  --model CNN \
  --product eth_usd_1m \
  --epochs 2 \
  --batch-size 32 \
  --experiment-name test_cnn_baseline
```
**Expected**: Should use TimeSeriesDataPipeline, train successfully
**Risk**: HIGH

### Test 3: MultiGranularityAttention with Auto-Detection
**Purpose**: Test new functionality - auto-detect granularity from product
```bash
python3 train.py \
  --model MultiGranularityAttention \
  --product eth_usd_1m \
  --epochs 2 \
  --batch-size 32 \
  --sequence-length 60 \
  --experiment-name test_mga_auto
```
**Expected**:
- Should use MultiGranularityDataPipeline
- Should auto-detect granularities=['1m']
- Should train successfully
**Risk**: MEDIUM - New functionality

### Test 4: Edge Case - Unusual Product Name
**Purpose**: Test granularity detection with edge cases
```bash
python3 train.py \
  --model MultiGranularityAttention \
  --product test_data \
  --epochs 1 \
  --batch-size 32 \
  --experiment-name test_edge_case
```
**Expected**: Should default to ['1m'] and continue (or fail gracefully)
**Risk**: LOW - Edge case

### Test 5: Unit Tests
**Purpose**: Ensure all existing tests still pass
```bash
python3 run_unit_tests.py
```
**Expected**: All 283 tests pass
**Risk**: HIGH - Comprehensive regression check

## Test Execution Order

1. **First**: Test 5 (Unit tests) - Fast, comprehensive
2. **Second**: Test 1 & 2 (Standard models) - Critical path validation
3. **Third**: Test 3 (MGA) - New functionality
4. **Optional**: Test 4 (Edge cases) - If time permits

## Success Criteria

**Minimum (Gate for proceeding):**
- ✅ All unit tests pass (Test 5)
- ✅ At least one standard model works (Test 1 OR Test 2)
- ✅ MGA auto-detection works (Test 3)

**Full validation:**
- All tests pass

## Identified Issues to Watch

1. **Config mutation**: We modify `config.data.granularities` - could this affect other parts?
2. **Import timing**: MultiGranularityDataPipeline imported conditionally - could cause issues?
3. **Pipeline compatibility**: Does TimeSeriesDataPipeline still work identically?
