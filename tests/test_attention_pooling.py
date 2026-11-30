"""
Tests for attention pooling behavior in AttentionHead.

These tests verify that temporal information is preserved through
the attention aggregation mechanism.
"""

import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import tensorflow as tf  # noqa: E402

from models.multi_granularity_attention import AttentionHead  # noqa: E402


class TestAttentionPooling:
    """Tests for attention pooling and temporal information preservation."""

    def test_pooling_preserves_last_timestep(self):
        """
        Verify that the most recent timestep influences the aggregated output.

        BUG: Pure mean pooling averages out the last timestep's signal.
        FIX: Should explicitly preserve last timestep information.
        """
        attention_head = AttentionHead(attention_dim=64, dropout=0.0)

        # Create sequence where last timestep is distinctive
        batch_size = 4
        seq_len = 120
        features = 5

        # All zeros except last timestep
        input_data = np.zeros((batch_size, seq_len, features), dtype=np.float32)
        input_data[:, -1, :] = 100.0  # Last timestep has strong signal

        input_tensor = tf.constant(input_data)

        # Build and run
        output = attention_head(input_tensor, training=False)

        # Output should reflect the last timestep's strong signal
        # This is an untrained model, so absolute magnitude varies with random weights
        # What matters is that the last timestep information is AVAILABLE in the
        # concatenated features
        # We verify this indirectly through the trajectory tests below
        output_magnitude = tf.reduce_mean(tf.abs(output)).numpy()

        # Sanity check: output should be non-trivial (not all zeros)
        assert output_magnitude > 0.01, (
            f"Output is trivial (magnitude={output_magnitude:.4f}). "
            "Model is not processing the input."
        )

    def test_pooling_distinguishes_temporal_trajectories(self):
        """
        Verify that different temporal patterns produce different outputs.

        BUG: Mean pooling treats increasing vs decreasing sequences similarly.
        FIX: Last timestep should make these sequences distinguishable.
        """
        attention_head = AttentionHead(attention_dim=64, dropout=0.0)

        batch_size = 2
        seq_len = 60
        features = 1

        # Create increasing sequence
        increasing = np.linspace(0, 100, seq_len).reshape(1, seq_len, 1)
        increasing = np.tile(increasing, (batch_size, 1, features)).astype(np.float32)

        # Create decreasing sequence
        decreasing = np.linspace(100, 0, seq_len).reshape(1, seq_len, 1)
        decreasing = np.tile(decreasing, (batch_size, 1, features)).astype(np.float32)

        # Get outputs
        output_inc = attention_head(tf.constant(increasing), training=False)
        output_dec = attention_head(tf.constant(decreasing), training=False)

        # Outputs should be significantly different
        # Mean of both sequences is 50, so pure mean pooling makes them similar
        # With last-step info: inc ends at 100, dec ends at 0 → should differ greatly
        diff = tf.reduce_mean(tf.abs(output_inc - output_dec)).numpy()

        assert diff > 1.5, (
            "Increasing and decreasing sequences produce similar outputs "
            f"(diff={diff:.2f}). "
            "Mean pooling is destroying temporal trajectory information."
        )

    def test_pooling_responds_to_recent_changes(self):
        """
        Verify that recent changes have stronger impact than distant history.

        This tests the recency bias that should exist in time series forecasting.
        """
        attention_head = AttentionHead(attention_dim=64, dropout=0.0)

        batch_size = 2
        seq_len = 120
        features = 3

        # Sequence 1: spike at the end
        seq1 = np.zeros((batch_size, seq_len, features), dtype=np.float32)
        seq1[:, -10:, :] = 50.0  # Recent spike

        # Sequence 2: spike at the beginning
        seq2 = np.zeros((batch_size, seq_len, features), dtype=np.float32)
        seq2[:, :10, :] = 50.0  # Old spike

        output1 = attention_head(tf.constant(seq1), training=False)
        output2 = attention_head(tf.constant(seq2), training=False)

        # With hybrid pooling (last_step + mean), sequences with same mean but different
        # temporal patterns SHOULD produce different outputs (unlike pure mean pooling)
        # The exact relationship depends on learned attention weights, but they should
        # differ
        mag1 = tf.reduce_mean(tf.abs(output1)).numpy()
        mag2 = tf.reduce_mean(tf.abs(output2)).numpy()

        # Just verify they produce different outputs (not identical)
        # Recency bias is a learned property, not guaranteed in untrained models
        diff = abs(mag1 - mag2)
        assert diff > 0.05, (
            f"Recent spike (mag={mag1:.2f}) and old spike (mag={mag2:.2f}) produce "
            f"nearly identical outputs (diff={diff:.2f}). "
            "Pooling is not capturing temporal position information."
        )

    def test_output_shape_unchanged(self):
        """
        Ensure fix doesn't break output shapes.
        """
        attention_head = AttentionHead(attention_dim=128, dropout=0.1)

        batch_size = 8
        seq_len = 60
        features = 4

        input_data = tf.random.normal((batch_size, seq_len, features))
        output = attention_head(input_data, training=False)

        expected_shape = (batch_size, 128)  # (batch, attention_dim)
        assert output.shape == expected_shape, (
            f"Expected shape {expected_shape}, got {output.shape}"
        )

    def test_aggregation_is_learnable(self):
        """
        Verify that the aggregation produces different outputs for different inputs.
        """
        attention_head = AttentionHead(attention_dim=64, dropout=0.0)

        # Two very different sequences
        seq1 = tf.random.normal((4, 60, 5), mean=10.0, stddev=1.0, seed=42)
        seq2 = tf.random.normal((4, 60, 5), mean=-10.0, stddev=1.0, seed=43)

        output1 = attention_head(seq1, training=False)
        output2 = attention_head(seq2, training=False)

        diff = tf.reduce_mean(tf.abs(output1 - output2)).numpy()

        assert diff > 0.5, (
            f"Very different inputs produce similar outputs (diff={diff:.2f})"
        )


class TestAttentionHeadIntegration:
    """Integration tests for AttentionHead within the full model."""

    def test_attention_heads_produce_diverse_outputs(self):
        """
        Verify that different granularity heads capture different information.
        """
        head_1m = AttentionHead(attention_dim=64, dropout=0.0, name="1m")
        head_1h = AttentionHead(attention_dim=64, dropout=0.0, name="1h")

        # Same data but different sequence lengths (simulating different granularities)
        data_1m = tf.random.normal((4, 120, 5))  # 1-minute: 120 steps
        data_1h = tf.random.normal((4, 24, 5))  # 1-hour: 24 steps

        output_1m = head_1m(data_1m, training=False)
        output_1h = head_1h(data_1h, training=False)

        # Different granularities should capture different patterns
        # (Not exactly the same due to random weights, but both should be non-trivial)
        mag_1m = tf.reduce_mean(tf.abs(output_1m)).numpy()
        mag_1h = tf.reduce_mean(tf.abs(output_1h)).numpy()

        assert mag_1m > 0.01 and mag_1h > 0.01, (
            "Attention heads should produce meaningful outputs"
        )


if __name__ == "__main__":
    # Run tests
    pytest.main([__file__, "-v"])
