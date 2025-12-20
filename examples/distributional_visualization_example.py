#!/usr/bin/env python3
"""
Example script demonstrating distributional visualization with fan charts.

This script shows how to:
1. Train a distributional model
2. Generate predictions with uncertainty quantification
3. Create fan charts showing confidence bands
4. Compute and display calibration statistics

Usage:
    python examples/distributional_visualization_example.py
"""

import sys
from pathlib import Path
import numpy as np
import tensorflow as tf

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from config import Config, DataConfig, ModelConfig, TrainingConfig, LoggingConfig
from models.distributional import create_distributional_model
from visualization import plot_fan_chart, plot_multi_step_fan_chart
from visualization import compute_coverage_statistics, print_coverage_statistics


def create_synthetic_data(n_samples=200, seq_len=60, horizon=10, n_features=3):
    """
    Generate synthetic time series data for demonstration.

    Returns:
        X: Input sequences (n_samples, seq_len, n_features)
        y: Target sequences (n_samples, horizon, n_features)
    """
    print("\n" + "=" * 70)
    print("  GENERATING SYNTHETIC DATA".center(70))
    print("=" * 70)

    t = np.arange(n_samples * seq_len)
    data = np.zeros((n_samples * seq_len, n_features))

    for i in range(n_features):
        # Random walk + seasonality + trend + noise
        random_walk = np.cumsum(np.random.randn(n_samples * seq_len)) * 0.1
        seasonality = 5 * np.sin(2 * np.pi * t / 30) + 3 * np.cos(2 * np.pi * t / 60)
        trend = 0.02 * t
        noise = np.random.randn(n_samples * seq_len) * 0.5

        data[:, i] = random_walk + seasonality + trend + noise

    # Create sequences
    X = []
    y = []

    for i in range(n_samples):
        start_idx = i * (seq_len // 2)  # Overlapping windows
        end_idx = start_idx + seq_len

        if end_idx + horizon < len(data):
            X.append(data[start_idx:end_idx, :])
            y.append(data[end_idx:end_idx + horizon, :])

    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.float32)

    print(f"✓ Generated data:")
    print(f"  X shape: {X.shape} (samples, sequence_length, features)")
    print(f"  y shape: {y.shape} (samples, horizon, features)")
    print(f"  Data range: [{data.min():.2f}, {data.max():.2f}]")
    print("=" * 70)

    return X, y


def create_simple_config():
    """Create a simple configuration for testing."""
    class SimpleConfig:
        class Data:
            sequence_length = 60
            forecast_horizon = 10
            features = ['feature_1', 'feature_2', 'feature_3']

        class Model:
            hidden_units = [64, 32]
            dropout = 0.1
            activation = 'relu'
            attention_dim = 64

        data = Data()
        model = Model()

    return SimpleConfig()


def main():
    """Run distributional visualization example."""
    print("\n" + "#" * 70)
    print("#" + "  DISTRIBUTIONAL VISUALIZATION EXAMPLE".center(68) + "#")
    print("#" * 70)

    # Set random seed for reproducibility
    np.random.seed(42)
    tf.random.set_seed(42)

    # Generate data
    X, y = create_synthetic_data(n_samples=200, seq_len=60, horizon=10, n_features=3)

    # Split into train/test
    split_idx = int(0.8 * len(X))
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]

    print(f"\nTrain set: {X_train.shape[0]} samples")
    print(f"Test set:  {X_test.shape[0]} samples")

    # Create distributional model
    print("\n" + "=" * 70)
    print("  CREATING DISTRIBUTIONAL MODEL".center(70))
    print("=" * 70)

    config = create_simple_config()
    quantiles = [0.1, 0.25, 0.5, 0.75, 0.9]

    model = create_distributional_model(
        model_type='attention',
        config=config,
        output_dim=3,  # Predict all 3 features
        quantiles=quantiles
    )

    # Build model with sample input to count parameters
    _ = model(X_train[:1], training=False)

    print(f"✓ Model created: {model.__class__.__name__}")
    print(f"  Distribution type: {model.dist_type}")
    print(f"  Quantiles: {quantiles}")
    print(f"  Parameters: {model.count_params():,}")
    print("=" * 70)

    # Quick training (just a few epochs for demonstration)
    print("\n" + "=" * 70)
    print("  TRAINING MODEL (5 epochs)".center(70))
    print("=" * 70)

    optimizer = tf.keras.optimizers.Adam(learning_rate=0.001)

    from models.distributional.quantile import quantile_loss

    for epoch in range(5):
        epoch_loss = []

        # Simple batch training
        batch_size = 16
        n_batches = len(X_train) // batch_size

        for i in range(n_batches):
            start = i * batch_size
            end = start + batch_size

            X_batch = X_train[start:end]
            y_batch = y_train[start:end]

            with tf.GradientTape() as tape:
                quantile_preds = model(X_batch, training=True)

                # Compute loss for each horizon
                losses = []
                for h in range(10):
                    preds_h = quantile_preds[:, h, :, :]
                    targets_h = y_batch[:, h, :]
                    loss_h = quantile_loss(targets_h, preds_h, quantiles)
                    losses.append(loss_h)

                loss = tf.reduce_mean(losses)

            gradients = tape.gradient(loss, model.trainable_variables)
            optimizer.apply_gradients(zip(gradients, model.trainable_variables))

            epoch_loss.append(loss.numpy())

        print(f"  Epoch {epoch + 1}/5: Loss = {np.mean(epoch_loss):.4f}")

    print("=" * 70)

    # Generate predictions
    print("\n" + "=" * 70)
    print("  GENERATING PREDICTIONS".center(70))
    print("=" * 70)

    quantile_preds = model(X_test, training=False).numpy()
    print(f"✓ Predictions shape: {quantile_preds.shape}")
    print(f"  (batch, horizon, features, quantiles)")
    print("=" * 70)

    # Create fan charts
    print("\n" + "=" * 70)
    print("  CREATING FAN CHART VISUALIZATIONS".center(70))
    print("=" * 70)

    output_dir = Path('results/distributional_viz_example')
    output_dir.mkdir(parents=True, exist_ok=True)

    # Fan chart for single horizon step (first forecast step)
    print("\n1. Single-step fan chart (first horizon)...")
    single_step_actual = y_test[:, 0, :]  # (samples, features)
    single_step_preds = quantile_preds[:, 0, :, :]  # (samples, features, quantiles)

    fig1 = plot_fan_chart(
        actual=single_step_actual,
        quantile_predictions=single_step_preds,
        quantile_levels=quantiles,
        feature_names=['Feature 1', 'Feature 2', 'Feature 3'],
        confidence_levels=[0.5, 0.8, 0.9],
        title="Distributional Forecast - Single Step (Horizon 1)",
        save_path=output_dir / "fan_chart_single_step.png"
    )

    print(f"   ✓ Saved: {output_dir / 'fan_chart_single_step.png'}")

    # Multi-step fan chart
    print("\n2. Multi-step trajectory fan charts...")

    # Prepare multi-step predictions (list of arrays, one per horizon)
    multi_step_preds = []
    for h in range(10):
        multi_step_preds.append(quantile_preds[:, h, :, :])  # (samples, features, quantiles)

    fig2 = plot_multi_step_fan_chart(
        actual=y_test,
        multi_step_quantile_predictions=multi_step_preds,
        quantile_levels=quantiles,
        feature_names=['Feature 1', 'Feature 2', 'Feature 3'],
        feature_idx=0,  # Plot first feature
        confidence_levels=[0.5, 0.8, 0.9],
        title="Multi-Step Forecast Trajectories - Feature 1",
        save_path=output_dir / "fan_chart_multi_step_feature1.png",
        max_examples=6
    )

    print(f"   ✓ Saved: {output_dir / 'fan_chart_multi_step_feature1.png'}")

    print("=" * 70)

    # Compute calibration statistics
    print("\n" + "=" * 70)
    print("  CALIBRATION ANALYSIS".center(70))
    print("=" * 70)

    stats = compute_coverage_statistics(
        actual=single_step_actual,
        quantile_predictions=single_step_preds,
        quantile_levels=quantiles,
        confidence_levels=[0.5, 0.8]
    )

    print_coverage_statistics(stats)

    # Summary
    print("\n" + "=" * 70)
    print("  EXAMPLE COMPLETE".center(70))
    print("=" * 70)

    print(f"\n✓ Generated visualizations saved to: {output_dir}/")
    print(f"\nFiles created:")
    print(f"  - fan_chart_single_step.png")
    print(f"  - fan_chart_multi_step_feature1.png")

    print("\n" + "=" * 70 + "\n")

    return 0


if __name__ == '__main__':
    sys.exit(main())
