#!/usr/bin/env python3
"""
Unit tests for Prioritized Experience Replay (PER) implementation.

Tests the SumTree data structure and PrioritizedReplayBuffer.
Includes performance profiling to identify bottlenecks.
"""

import unittest
import sys
from pathlib import Path
import numpy as np

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from training.per import SumTree, PrioritizedReplayBuffer  # noqa: E402
from tests.test_utils import (  # noqa: E402
    timed_test,
    print_test_summary,
    start_test_suite,
)


class TestSumTree(unittest.TestCase):
    """Test SumTree data structure."""

    @timed_test(expected_time=0.0001)
    def test_initialization(self):
        """Test tree initialization."""
        tree = SumTree(capacity=4)
        self.assertEqual(tree.capacity, 4)
        self.assertEqual(tree.num_entries, 0)
        self.assertEqual(tree.total(), 0.0)

    @timed_test(expected_time=0.0001)
    def test_add_single(self):
        """Test adding single element."""
        tree = SumTree(capacity=4)
        tree.add(1.5, data_idx=0)

        self.assertEqual(tree.num_entries, 1)
        self.assertAlmostEqual(tree.total(), 1.5, places=5)

    @timed_test(expected_time=0.0001)
    def test_add_multiple(self):
        """Test adding multiple elements."""
        tree = SumTree(capacity=4)
        tree.add(1.0, 0)
        tree.add(2.0, 1)
        tree.add(3.0, 2)
        tree.add(4.0, 3)

        self.assertEqual(tree.num_entries, 4)
        self.assertAlmostEqual(tree.total(), 10.0, places=5)

    @timed_test(expected_time=0.0001)
    def test_circular_buffer(self):
        """Test circular buffer behavior when capacity exceeded."""
        tree = SumTree(capacity=4)

        # Add 4 elements
        for i in range(4):
            tree.add(float(i + 1), i)

        # Add 5th element (should overwrite first)
        tree.add(5.0, 4)

        self.assertEqual(tree.num_entries, 4)  # Still at capacity
        # Total should be 2+3+4+5 = 14 (replaced 1 with 5)
        self.assertAlmostEqual(tree.total(), 14.0, places=5)

    @timed_test(expected_time=0.0001)
    def test_update(self):
        """Test updating priorities."""
        tree = SumTree(capacity=4)
        tree.add(1.0, 0)
        tree.add(2.0, 1)

        # Initial total
        self.assertAlmostEqual(tree.total(), 3.0, places=5)

        # Update first element (at tree index capacity-1 = 3)
        tree_idx = tree.capacity - 1
        tree.update(tree_idx, 5.0)

        # New total should be 5+2 = 7
        self.assertAlmostEqual(tree.total(), 7.0, places=5)

    @timed_test(expected_time=0.0001)
    def test_get_sampling(self):
        """Test sampling from tree."""
        tree = SumTree(capacity=4)
        tree.add(1.0, 0)
        tree.add(2.0, 1)
        tree.add(3.0, 2)
        tree.add(4.0, 3)

        # Sample from different segments
        # Total = 10, so value in [0, 10]

        # Value 0.5 should hit first leaf (priority 1.0)
        idx, priority, data_idx = tree.get(0.5)
        self.assertEqual(data_idx, 0)
        self.assertAlmostEqual(priority, 1.0, places=5)

        # Value 9.5 should hit last leaf (priority 4.0)
        idx, priority, data_idx = tree.get(9.5)
        self.assertEqual(data_idx, 3)
        self.assertAlmostEqual(priority, 4.0, places=5)

    @timed_test(expected_time=0.001)
    def test_sampling_distribution(self):
        """Test that sampling distribution matches priorities."""
        tree = SumTree(capacity=20)

        # Add elements with linearly increasing priorities
        for i in range(20):
            tree.add(float(i + 1), i)

        # Sample a few times and check distribution
        samples = []
        total = tree.total()
        for _ in range(100):  # Reduced from 1000
            value = np.random.uniform(0, total)
            _, _, data_idx = tree.get(value)
            samples.append(data_idx)

        # Higher indices should be sampled more often
        # Mean should be > 10 (middle) since priorities increase
        mean_sample = np.mean(samples)
        self.assertGreater(mean_sample, 10)


class TestPrioritizedReplayBuffer(unittest.TestCase):
    """Test PrioritizedReplayBuffer."""

    @timed_test(expected_time=0.0001)
    def test_initialization(self):
        """Test buffer initialization."""
        buffer = PrioritizedReplayBuffer(
            capacity=100, alpha=0.6, beta=0.4, epsilon=0.01
        )

        self.assertEqual(buffer.capacity, 100)
        self.assertEqual(buffer.alpha, 0.6)
        self.assertEqual(buffer.beta, 0.4)
        self.assertEqual(buffer.epsilon, 0.01)
        self.assertEqual(len(buffer), 0)

    @timed_test(expected_time=0.0002)
    def test_add_experience(self):
        """Test adding experiences."""
        buffer = PrioritizedReplayBuffer(capacity=10)

        X = np.random.randn(6, 3)  # Smaller for speed
        y = np.random.randn(1, 1)

        buffer.add(X, y, error=0.5)

        self.assertEqual(len(buffer), 1)
        self.assertEqual(len(buffer.data_X), 1)
        self.assertEqual(len(buffer.data_y), 1)

    @timed_test(expected_time=0.0002)
    def test_add_without_error(self):
        """Test adding experiences without explicit error (max priority)."""
        buffer = PrioritizedReplayBuffer(capacity=10)

        X = np.random.randn(12, 5)
        y = np.random.randn(1, 1)

        # First addition without error should use default priority
        buffer.add(X, y, error=None)
        self.assertEqual(len(buffer), 1)

    @timed_test(expected_time=0.0002)
    def test_circular_buffer_behavior(self):
        """Test buffer overwrites when capacity exceeded."""
        buffer = PrioritizedReplayBuffer(capacity=5)

        # Add 10 experiences
        for i in range(10):
            X = np.random.randn(12, 5)
            y = np.random.randn(1, 1)
            buffer.add(X, y, error=float(i))

        # Buffer should only hold 5
        self.assertEqual(len(buffer), 5)
        self.assertEqual(len(buffer.data_X), 5)

    @timed_test(expected_time=0.001)
    def test_sample_batch(self):
        """Test sampling a batch."""
        buffer = PrioritizedReplayBuffer(capacity=50, alpha=0.6, beta=0.4)

        # Add experiences (smaller and fewer)
        seq_len, features = 6, 3
        horizon, outputs = 1, 1

        for i in range(20):  # Reduced from 50
            X = np.random.randn(seq_len, features)
            y = np.random.randn(horizon, outputs)
            error = np.random.rand()
            buffer.add(X, y, error)

        # Sample batch
        batch_size = 4  # Reduced from 8
        X_batch, y_batch, weights, indices = buffer.sample(batch_size)

        # Check shapes
        self.assertEqual(X_batch.shape, (batch_size, seq_len, features))
        self.assertEqual(y_batch.shape, (batch_size, horizon, outputs))
        self.assertEqual(weights.shape, (batch_size,))
        self.assertEqual(indices.shape, (batch_size,))

        # Weights should be normalized (max weight = 1)
        self.assertLessEqual(weights.max(), 1.0)
        self.assertGreaterEqual(weights.min(), 0.0)

    @timed_test(expected_time=0.005)
    def test_importance_sampling_weights(self):
        """Test that importance sampling weights are computed correctly."""
        buffer = PrioritizedReplayBuffer(capacity=30, alpha=0.6, beta=1.0)

        # Add experiences with uniform errors
        for i in range(15):  # Reduced from 50
            X = np.random.randn(6, 3)
            y = np.random.randn(1, 1)
            buffer.add(X, y, error=0.1)  # All same error

        # Sample batch
        X_batch, y_batch, weights, indices = buffer.sample(4)

        # With uniform priorities, all weights should be similar
        weight_std = np.std(weights)
        self.assertLess(weight_std, 0.1)  # Low variance

    @timed_test(expected_time=0.0003)
    def test_update_priorities(self):
        """Test updating priorities after sampling."""
        buffer = PrioritizedReplayBuffer(capacity=30, alpha=0.6, beta=0.4)

        # Add experiences
        for i in range(15):  # Reduced from 50
            X = np.random.randn(6, 3)
            y = np.random.randn(1, 1)
            buffer.add(X, y, error=0.1)

        # Sample and get old total
        X_batch, y_batch, weights, indices = buffer.sample(4)
        old_total = buffer.tree.total()

        # Update with higher errors
        new_errors = np.ones(4) * 1.0  # Much higher than 0.1
        buffer.update_priorities(indices, new_errors)

        # Total priority should increase
        new_total = buffer.tree.total()
        self.assertGreater(new_total, old_total)

    @timed_test(expected_time=0.001)
    def test_beta_annealing(self):
        """Test that beta increases with sampling."""
        buffer = PrioritizedReplayBuffer(
            capacity=30,
            alpha=0.6,
            beta=0.4,
            beta_increment=0.01,  # Larger increment for faster testing
        )

        # Add experiences
        for i in range(15):
            X = np.random.randn(6, 3)
            y = np.random.randn(1, 1)
            buffer.add(X, y, error=0.1)

        initial_beta = buffer.beta

        # Sample a few times
        for _ in range(10):  # Reduced from 100
            buffer.sample(4)

        # Beta should have increased
        self.assertGreater(buffer.beta, initial_beta)

        # Beta should not exceed 1.0
        self.assertLessEqual(buffer.beta, 1.0)

    @timed_test(expected_time=0.005)
    def test_prioritization_effect(self):
        """Test that high-priority experiences are sampled more often."""
        buffer = PrioritizedReplayBuffer(capacity=20, alpha=1.0, beta=0.0)

        # Add experiences: first half with low error, second half with high error
        for i in range(20):
            X = np.random.randn(6, 3)
            y = np.random.randn(1, 1)
            error = 0.01 if i < 10 else 1.0  # High error for indices 10-19
            buffer.add(X, y, error)

        # Sample a moderate number of times
        high_error_count = 0
        num_samples = 100  # Reduced from 1000

        for _ in range(num_samples):
            _, _, _, indices = buffer.sample(1)
            # Map tree-leaf index back to the data slot. Leaves live at
            # [tree_capacity - 1, tree_capacity + capacity - 2], where
            # tree_capacity is the next power of 2 of capacity (SumTree
            # internal padding). Use tree_capacity, not capacity.
            data_idx = indices[0] - buffer.tree.tree_capacity + 1
            if 10 <= data_idx < 20:
                high_error_count += 1

        # High-error experiences should be sampled more than 50% of the time
        # (they are 10/20 = 50% of data but have much higher priority)
        high_error_ratio = high_error_count / num_samples
        self.assertGreater(high_error_ratio, 0.7)  # Should be > 70%


class TestPERIntegration(unittest.TestCase):
    """Integration tests for PER in training context."""

    @unittest.skip("Slow integration test - run separately")
    def test_realistic_workflow(self):
        """Test realistic PER workflow (SLOW - run separately)."""
        buffer = PrioritizedReplayBuffer(capacity=1000, alpha=0.6, beta=0.4)

        # Simulate collecting experiences
        for i in range(500):
            X = np.random.randn(24, 7)  # Longer sequences, more features
            y = np.random.randn(1, 2)  # Multi-output
            initial_error = np.random.rand()
            buffer.add(X, y, error=initial_error)

        # Simulate training loop
        for epoch in range(5):
            for batch_idx in range(20):  # 20 batches per epoch
                # Sample batch
                X_batch, y_batch, weights, indices = buffer.sample(32)

                # Simulate forward pass and compute errors
                # (In real training, these would be actual prediction errors)
                errors = np.random.rand(32)

                # Update priorities
                buffer.update_priorities(indices, errors)

        # After training, buffer should still be valid
        self.assertEqual(len(buffer), 500)

        # Can still sample
        X_batch, y_batch, weights, indices = buffer.sample(16)
        self.assertEqual(X_batch.shape[0], 16)


if __name__ == "__main__":
    print("=" * 70)
    print("PER (Prioritized Experience Replay) Unit Tests")
    print("=" * 70)
    print()

    start_test_suite()
    unittest.main(verbosity=2, exit=False)
    print_test_summary()
