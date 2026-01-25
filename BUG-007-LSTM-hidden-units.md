# BUG-007: LSTM fails when hidden_units not specified

## Status
🐛 **Confirmed** - Pre-existing bug (not introduced by feature/add-multigranularity-to-train)

## Severity
**Medium** - Prevents basic LSTM training via train.py

## Description
When using `train.py` with LSTM model without explicitly specifying `--hidden-units`, the training fails with:
```
TypeError: 'NoneType' object is not iterable
```

## Root Cause
In `models/lstm.py:77`:
```python
for i, units in enumerate(self.lstm_units):
```
`self.lstm_units` is None when `config.model.hidden_units` is not set.

## To Reproduce
```bash
python3 train.py --model LSTM --product eth_usd_1m --epochs 2
```

**Expected**: Should use default hidden units (e.g., [64, 32])
**Actual**: Crashes with TypeError

## Workaround
Explicitly specify hidden units:
```bash
python3 train.py --model LSTM --product eth_usd_1m --epochs 2 --hidden-units 64 32
```

## Impact
- Users cannot use LSTM with simple CLI commands
- Same issue likely affects GRU, RNN models
- Does NOT affect MLP, CNN, or other models

## Verification
Tested on both branches:
- `fix/lr-schedule-early-stopping`: ❌ FAIL
- `feature/add-multigranularity-to-train`: ❌ FAIL (same error)

Confirms this is pre-existing, not a regression.

## Proposed Fix
1. Add default value in `config.py` ModelConfig:
   ```python
   hidden_units: List[int] = field(default_factory=lambda: [64, 32])
   ```

2. Or handle None in LSTM model:
   ```python
   self.lstm_units = lstm_units if lstm_units is not None else [64, 32]
   ```

## Test Plan
1. Create `tests/test_lstm_defaults.py`
2. Test LSTM without --hidden-units
3. Test GRU, RNN without --hidden-units
4. Verify default values work

## Priority
**Medium** - Should fix before merging to develop, but doesn't block current feature work.

## Related
- Discovered during validation of feature/add-multigranularity-to-train
- Part of comprehensive quality assurance process
