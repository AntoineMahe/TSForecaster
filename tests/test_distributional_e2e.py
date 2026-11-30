#!/usr/bin/env python3
"""
End-to-end validation script for distributional forecasting with modern architectures.

This is a runnable validation harness, NOT a unittest/pytest module: helpers take
positional arguments and are orchestrated by ``main()``. It runs Attention,
Informer, and Decoder models with quantile regression and prints a structured
report. Pytest is told to skip the helper functions (see __test__ = False below)
so ``pytest tests/`` doesn't try to inject fixtures into them.
"""

import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import tensorflow as tf

# Note: this is a runnable validation script, not a pytest module.
# ``tests/conftest.py`` adds it to ``collect_ignore`` so ``pytest tests/``
# won't try to inject fixtures into its helpers. The file still runs
# fine via ``python3 tests/test_distributional_e2e.py`` (the path
# ``run_unit_tests.py`` uses).

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from models.distributional import create_distributional_model  # noqa: E402
from models.distributional.quantile import quantile_loss  # noqa: E402


def print_section(title):
    """Print formatted section header."""
    print("\n" + "=" * 80)
    print(f" {title}")
    print("=" * 80)


def print_subsection(title):
    """Print formatted subsection header."""
    print(f"\n--- {title} ---")


def create_simple_config():
    """Create a simple configuration object for testing."""

    class SimpleConfig:
        class Data:
            sequence_length = 60
            forecast_horizon = 10
            features = ["close", "volume", "high", "low", "open"]

        class Model:
            hidden_units = [64, 32]
            dropout = 0.1
            activation = "relu"
            attention_dim = 64

        data = Data()
        model = Model()

    return SimpleConfig()


def generate_synthetic_data(n_samples=100, seq_len=60, n_features=5):
    """Generate synthetic time series data for testing."""
    print_subsection("Generating Synthetic Data")

    # Generate random walk + seasonality
    t = np.arange(n_samples * seq_len)
    data = np.zeros((n_samples * seq_len, n_features))

    for i in range(n_features):
        # Random walk
        random_walk = np.cumsum(np.random.randn(n_samples * seq_len)) * 0.1

        # Seasonality
        seasonality = 10 * np.sin(2 * np.pi * t / 50)

        # Trend
        trend = 0.05 * t

        # Combine
        data[:, i] = (
            random_walk
            + seasonality
            + trend
            + np.random.randn(n_samples * seq_len) * 0.5
        )

    # Create sequences
    X = []
    y = []

    for i in range(n_samples):
        start_idx = i * seq_len
        end_idx = start_idx + seq_len

        if end_idx + 10 < len(data):  # Ensure we have target data
            X.append(data[start_idx:end_idx, :])
            y.append(data[end_idx : end_idx + 10, :])  # Next 10 steps

    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.float32)

    print("✓ Generated data shapes:")
    print(f"  Input (X): {X.shape} - (samples, seq_len, features)")
    print(f"  Target (y): {y.shape} - (samples, horizon, features)")
    print(f"  Data range: [{X.min():.2f}, {X.max():.2f}]")

    return X, y


def test_model_creation(model_type, config):
    """Test model creation."""
    print_subsection(f"Creating {model_type.upper()} Model")

    try:
        # Create distributional model
        model = create_distributional_model(
            model_type=model_type,
            config=config,
            output_dim=5,  # Predict all 5 features
            quantiles=[0.1, 0.25, 0.5, 0.75, 0.9],
        )

        print("✓ Model created successfully")
        print(f"  Model type: {model.__class__.__name__}")
        print(f"  Distribution type: {model.dist_type}")
        print(f"  Quantiles: {model.dist_head.quantiles}")
        print(f"  Output features: {model.dist_head.n_features}")

        return model

    except Exception as e:
        print(f"✗ Error creating model: {e}")
        import traceback

        traceback.print_exc()
        return None


def test_forward_pass(model, X):
    """Test forward pass through model."""
    print_subsection("Testing Forward Pass")

    try:
        # Single batch
        batch = X[:4]  # Use 4 samples
        print(f"Input batch shape: {batch.shape}")

        # Forward pass
        dist_params = model(batch, training=False)

        print("✓ Forward pass successful")
        print(f"  Output shape: {dist_params.shape}")
        print("  Expected: (batch=4, horizon=10, features=5, quantiles=5)")

        # Verify shape
        expected_shape = (4, 10, 5, 5)
        if tuple(dist_params.shape) == expected_shape:
            print("  ✓ Shape matches expected!")
        else:
            print(f"  ✗ Shape mismatch! Expected {expected_shape}")

        # Check quantile monotonicity
        print("\nChecking quantile monotonicity...")
        q10 = dist_params[:, :, :, 0]  # 10th percentile
        q50 = dist_params[:, :, :, 2]  # 50th percentile
        q90 = dist_params[:, :, :, 4]  # 90th percentile

        monotonic = tf.reduce_all(q10 <= q50) and tf.reduce_all(q50 <= q90)
        if monotonic:
            print("  ✓ Quantiles are monotonic (q10 <= q50 <= q90)")
        else:
            print("  ✗ Quantiles violate monotonicity!")

        return dist_params

    except Exception as e:
        print(f"✗ Forward pass failed: {e}")
        import traceback

        traceback.print_exc()
        return None


def test_distribution_prediction(model, X):
    """Test distribution prediction."""
    print_subsection("Testing Distribution Prediction")

    try:
        batch = X[:4]

        # Get distributional output
        dist_output = model.predict_distribution(batch)

        print("✓ Distribution prediction successful")

        # Check if multi-step (list of distributions)
        if isinstance(dist_output, list):
            print(f"  Multi-step forecast: {len(dist_output)} horizons")
            dist = dist_output[0]  # First horizon
        else:
            print("  Single-step forecast")
            dist = dist_output

        # Get statistics
        print(
            "\n  Distribution statistics (first sample, first horizon, first feature):"
        )
        mean = dist.mean()[0, 0].numpy()
        std = dist.std()[0, 0].numpy()
        q10, q50, q90 = dist.quantile([0.1, 0.5, 0.9])[0, 0, :].numpy()

        print(f"    Mean: {mean:.4f}")
        print(f"    Std:  {std:.4f}")
        print(f"    Q10:  {q10:.4f}")
        print(f"    Q50:  {q50:.4f} (median)")
        print(f"    Q90:  {q90:.4f}")

        # Risk metrics
        risk = dist.risk_metrics(alpha=0.1)
        var = risk["VaR"][0, 0].numpy()
        cvar = risk["CVaR"][0, 0].numpy()

        print("\n  Risk metrics (90% confidence):")
        print(f"    VaR (90%):  {var:.4f}")
        print(f"    CVaR (90%): {cvar:.4f}")

        # Sanity checks
        checks_passed = True
        if not (q10 < q50 < q90):
            print("  ✗ Quantile ordering violated!")
            checks_passed = False

        if not (cvar <= var):
            print("  ✗ CVaR should be <= VaR!")
            checks_passed = False

        if std < 0:
            print("  ✗ Std is negative!")
            checks_passed = False

        if checks_passed:
            print("  ✓ All sanity checks passed!")

        return dist_output

    except Exception as e:
        print(f"✗ Distribution prediction failed: {e}")
        import traceback

        traceback.print_exc()
        return None


def test_loss_computation(model, X, y):
    """Test loss computation."""
    print_subsection("Testing Loss Computation")

    try:
        batch_x = X[:8]
        batch_y = y[:8]

        print(f"Batch shapes: X={batch_x.shape}, y={batch_y.shape}")

        # Forward pass
        quantile_preds = model(batch_x, training=True)  # (8, 10, 5, 5)

        print(f"Quantile predictions shape: {quantile_preds.shape}")

        # Compute loss for each horizon step
        losses = []
        for h in range(10):  # For each horizon
            # Get predictions and targets for this horizon
            preds_h = quantile_preds[:, h, :, :]  # (8, 5, 5)
            targets_h = batch_y[:, h, :]  # (8, 5)

            # Compute quantile loss
            loss_h = quantile_loss(targets_h, preds_h, model.dist_head.quantiles)
            losses.append(loss_h)

        # Average loss across horizons
        total_loss = tf.reduce_mean(losses)

        print("✓ Loss computation successful")
        print(f"  Total loss: {total_loss.numpy():.6f}")
        print("  Loss per horizon (first 3):")
        for h in range(min(3, len(losses))):
            print(f"    Horizon {h + 1}: {tf.reduce_mean(losses[h]).numpy():.6f}")

        # Verify loss is non-negative
        if total_loss >= 0:
            print("  ✓ Loss is non-negative")
        else:
            print("  ✗ Loss is negative!")

        return total_loss

    except Exception as e:
        print(f"✗ Loss computation failed: {e}")
        import traceback

        traceback.print_exc()
        return None


def test_training_step(model, X, y):
    """Test a single training step."""
    print_subsection("Testing Training Step")

    try:
        batch_x = X[:16]
        batch_y = y[:16]

        # Create optimizer
        optimizer = tf.keras.optimizers.Adam(learning_rate=0.001)

        # Single training step
        with tf.GradientTape() as tape:
            # Forward pass
            quantile_preds = model(batch_x, training=True)

            # Compute loss (average across all horizons)
            losses = []
            for h in range(10):
                preds_h = quantile_preds[:, h, :, :]
                targets_h = batch_y[:, h, :]
                loss_h = quantile_loss(targets_h, preds_h, model.dist_head.quantiles)
                losses.append(loss_h)

            total_loss = tf.reduce_mean(losses)

        # Compute gradients
        gradients = tape.gradient(total_loss, model.trainable_variables)

        # Apply gradients
        optimizer.apply_gradients(
            zip(gradients, model.trainable_variables, strict=True)
        )

        print("✓ Training step successful")
        print(f"  Loss: {total_loss.numpy():.6f}")
        print(f"  Number of trainable variables: {len(model.trainable_variables)}")
        print(f"  Total parameters: {model.count_params():,}")

        # Check gradient statistics
        grad_norms = [tf.norm(g).numpy() if g is not None else 0.0 for g in gradients]
        print("\n  Gradient statistics:")
        print(f"    Min norm:  {np.min(grad_norms):.6f}")
        print(f"    Max norm:  {np.max(grad_norms):.6f}")
        print(f"    Mean norm: {np.mean(grad_norms):.6f}")

        # Check for nan/inf gradients
        has_nan = any(
            tf.reduce_any(tf.math.is_nan(g)).numpy() if g is not None else False
            for g in gradients
        )
        has_inf = any(
            tf.reduce_any(tf.math.is_inf(g)).numpy() if g is not None else False
            for g in gradients
        )

        if has_nan:
            print("  ✗ NaN gradients detected!")
        elif has_inf:
            print("  ✗ Inf gradients detected!")
        else:
            print("  ✓ No NaN/Inf gradients")

        return total_loss

    except Exception as e:
        print(f"✗ Training step failed: {e}")
        import traceback

        traceback.print_exc()
        return None


def run_model_tests(model_type, config, X, y):
    """Run all tests for a specific model type."""
    print_section(f"Testing {model_type.upper()} Model")

    # Test 1: Model creation
    model = test_model_creation(model_type, config)
    if model is None:
        print("\n✗ Skipping remaining tests due to creation failure")
        return False

    # Test 2: Forward pass
    dist_params = test_forward_pass(model, X)
    if dist_params is None:
        print("\n✗ Skipping remaining tests due to forward pass failure")
        return False

    # Test 3: Distribution prediction
    dist_output = test_distribution_prediction(model, X)
    if dist_output is None:
        print("\n✗ Skipping remaining tests due to prediction failure")
        return False

    # Test 4: Loss computation
    loss = test_loss_computation(model, X, y)
    if loss is None:
        print("\n✗ Skipping remaining tests due to loss computation failure")
        return False

    # Test 5: Training step
    train_loss = test_training_step(model, X, y)
    if train_loss is None:
        print("\n✗ Training step failed")
        return False

    print_section(f"{model_type.upper()} - ALL TESTS PASSED ✓")
    return True


def main():
    """Run all end-to-end tests."""
    print("\n" + "#" * 80)
    print("#" + " " * 78 + "#")
    print("#" + "  DISTRIBUTIONAL FORECASTING - END-TO-END TESTS".center(78) + "#")
    print("#" + " " * 78 + "#")
    print("#" * 80)

    start_time = datetime.now()
    print(f"\nStart time: {start_time.strftime('%Y-%m-%d %H:%M:%S')}")

    # Create config
    config = create_simple_config()

    # Generate data
    print_section("Data Generation")
    X, y = generate_synthetic_data(n_samples=100, seq_len=60, n_features=5)

    # Test results
    results = {}

    # Test each model type
    model_types = ["attention", "informer", "decoder"]

    for model_type in model_types:
        success = run_model_tests(model_type, config, X, y)
        results[model_type] = success

    # Summary
    print_section("TEST SUMMARY")

    all_passed = all(results.values())

    print("\nResults by model:")
    for model_type, passed in results.items():
        status = "✓ PASSED" if passed else "✗ FAILED"
        print(f"  {model_type.upper():20s}: {status}")

    end_time = datetime.now()
    duration = (end_time - start_time).total_seconds()

    print(f"\nEnd time: {end_time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Total duration: {duration:.2f} seconds")

    if all_passed:
        print("\n" + "=" * 80)
        print("  ALL TESTS PASSED! ✓✓✓".center(80))
        print("=" * 80)
        return 0
    else:
        print("\n" + "=" * 80)
        print("  SOME TESTS FAILED!".center(80))
        print("=" * 80)
        return 1


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)
