# Known Issues & Solutions

## Docker Compose Argument Parsing Issue

**Issue**: Using `docker compose exec -T` causes argument parsing errors with multi-value arguments.

**Symptoms**:
```bash
docker compose exec -T forcasttraining python3 train.py --hidden-units 64 32 ...
# ERROR: argument --hidden-units: invalid int value: ''
```

**Root Cause**: The `-T` flag (disable pseudo-TTY allocation) interferes with argparse's `nargs='+'` or `nargs='*'` handling.

**Solution**: Remove the `-T` flag from docker compose exec commands:

```bash
# ❌ WRONG - causes parsing errors
docker compose exec -T forcasttraining python3 train.py --hidden-units 64 32

# ✅ CORRECT - works properly
docker compose exec forcasttraining python3 train.py --hidden-units 64 32
```

**Affected Arguments**:
- `--hidden-units` (nargs='+')
- `--target-columns` (nargs='*')
- Any other multi-value arguments

**Note**: This only affects interactive docker exec commands. The `docker compose run --rm` command works fine with or without `-T`.

**Workaround for Non-Interactive Use**: Use `docker compose run --rm` instead:
```bash
docker compose run --rm forcasttraining python3 train.py --hidden-units 64 32
```

## Status
- **Discovered**: 2025-11-26
- **Severity**: Low (easy workaround)
- **Fix**: Documentation updated
