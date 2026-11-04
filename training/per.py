#!/usr/bin/env python3
"""
Prioritized Experience Replay (PER) for time-series forecasting.

Based on: Schaul et al., "Prioritized experience replay," arXiv:1511.05952, 2015
Paper URL: https://arxiv.org/abs/1511.05952

PER samples training data based on their TD-error (prediction error) rather than
uniformly. Samples with higher errors are more likely to be selected, allowing
the network to focus on harder examples.

From the RSS boat paper:
    "Training data quality poses a challenge during the learning process
    and several solutions have been suggested [4], [5]."

PER was tested alongside standard (STD) and gradient-based (GRAD) sampling
on both 1-step and 5-step prediction horizons for boat and drone datasets.
"""

import logging

import numpy as np
import tensorflow as tf


class SumTree:
    """
    Binary sum tree data structure for efficient priority sampling.

    The sum tree allows O(log n) updates and O(log n) sampling.
    Each leaf stores a priority, and each node stores the sum of its children.

    Structure:
        Root = sum of all priorities
        Leaves = individual priorities
        Sampling: Generate random value in [0, total_sum], traverse tree

    This is more efficient than naive weighted sampling O(n).
    """

    def __init__(self, capacity: int):
        """
        Initialize sum tree.

        The tree is a balanced binary heap whose leaves count is rounded up
        to the next power of two so traversal is well-defined for any
        ``capacity``. ``self.capacity`` keeps the user-facing buffer size;
        ``self.tree_capacity`` is the (>= ``capacity``) power-of-two leaf
        count used for tree indexing. Leaf positions in
        ``[capacity, tree_capacity)`` are padding — they stay at priority 0
        and are never sampled because ``_retrieve`` descends along
        cumulative-priority paths.

        Args:
            capacity: Maximum number of experiences to store
        """
        if capacity < 1:
            raise ValueError(f"capacity must be >= 1, got {capacity}")
        self.capacity = capacity
        # Round up to next power of two so leaves form a balanced level
        self.tree_capacity = 1 << int(np.ceil(np.log2(max(capacity, 2))))
        self.tree_size = 2 * self.tree_capacity - 1
        self.tree = np.zeros(self.tree_size)
        self.data_pointer = 0
        self.num_entries = 0

    def _propagate(self, idx: int, change: float):
        """
        Propagate priority change up the tree.

        Args:
            idx: Leaf index in tree
            change: Change in priority value
        """
        parent = (idx - 1) // 2
        # Extract scalar from numpy array if needed (handles 0-d arrays)
        change_scalar = (
            np.asarray(change).item()
            if isinstance(change, (np.ndarray, np.generic))
            else float(change)
        )
        self.tree[parent] += change_scalar

        if parent != 0:
            self._propagate(parent, change_scalar)

    def _retrieve(self, idx: int, value: float) -> int:
        """
        Retrieve leaf index for a given cumulative value.

        Args:
            idx: Current node index
            value: Target cumulative priority

        Returns:
            Leaf index
        """
        left = 2 * idx + 1
        right = left + 1

        # Leaf node
        if left >= len(self.tree):
            return idx

        # Traverse left or right
        if value <= self.tree[left]:
            return self._retrieve(left, value)
        else:
            return self._retrieve(right, value - self.tree[left])

    def total(self) -> float:
        """Get total sum of all priorities."""
        return self.tree[0]

    def add(self, priority: float, data_idx: int):
        """
        Add new priority to tree.

        Args:
            priority: Priority value (usually |TD-error| + epsilon)
            data_idx: Index in data buffer
        """
        # Leaves live in [tree_capacity - 1, 2*tree_capacity - 2]; map data_pointer to a
        # leaf
        tree_idx = self.data_pointer + self.tree_capacity - 1

        # Update data pointer
        self.data_pointer = (self.data_pointer + 1) % self.capacity
        if self.num_entries < self.capacity:
            self.num_entries += 1

        # Update tree
        self.update(tree_idx, priority)

    def update(self, tree_idx: int, priority: float):
        """
        Update priority for existing entry.

        Args:
            tree_idx: Tree index (leaf)
            priority: New priority value
        """
        # Extract scalar from numpy array if needed (handles 0-d arrays)
        priority_scalar = (
            np.asarray(priority).item()
            if isinstance(priority, (np.ndarray, np.generic))
            else float(priority)
        )
        change = priority_scalar - self.tree[tree_idx]
        self.tree[tree_idx] = priority_scalar
        self._propagate(tree_idx, change)

    def get(self, value: float) -> tuple[int, float, int]:
        """
        Sample a leaf based on cumulative priority value.

        Args:
            value: Random value in [0, total_sum]

        Returns:
            tree_idx: Index in tree
            priority: Priority value
            data_idx: Index in data buffer (always < ``self.num_entries`` for
                non-empty trees because padding leaves have priority 0)
        """
        idx = self._retrieve(0, value)
        data_idx = idx - self.tree_capacity + 1
        return idx, self.tree[idx], data_idx


class PrioritizedReplayBuffer:
    """
    Prioritized Experience Replay buffer for time-series data.

    Stores (X, y) pairs with priorities based on prediction error.
    Samples batches with probability proportional to priority^alpha.
    Uses importance sampling weights to correct for sampling bias.

    From Schaul et al. (2015):
        P(i) = p_i^alpha / sum(p_k^alpha)
        w_i = (N * P(i))^(-beta) / max_w

    where:
        - alpha: How much prioritization to use (0 = uniform, 1 = full priority)
        - beta: Importance sampling correction (0 = none, 1 = full correction)
        - p_i: Priority (usually |TD-error| + epsilon)
    """

    def __init__(
        self,
        capacity: int,
        alpha: float = 0.6,
        beta: float = 0.4,
        beta_increment: float = 0.001,
        epsilon: float = 0.01,
    ):
        """
        Initialize PER buffer.

        Args:
            capacity: Maximum buffer size
            alpha: Priority exponent (0 = uniform, 1 = full priority)
            beta: Importance sampling exponent (annealed to 1)
            beta_increment: How much to increase beta per sample
            epsilon: Small constant added to priorities (avoid zero)
        """
        self.tree = SumTree(capacity)
        self.capacity = capacity
        self.alpha = alpha
        self.beta = beta
        self.beta_increment = beta_increment
        self.epsilon = epsilon

        # Data storage
        self.data_X = []
        self.data_y = []

        self.logger = logging.getLogger(self.__class__.__name__)
        self.logger.info(
            f"PER buffer initialized: capacity={capacity}, "
            f"alpha={alpha}, beta={beta}, epsilon={epsilon}"
        )

    def add(self, X: np.ndarray, y: np.ndarray, error: float | None = None):
        """
        Add experience to buffer.

        Args:
            X: Input sequence
            y: Target value
            error: TD-error (prediction error). If None, uses max priority
        """
        # Use max priority for new experiences (optimistic initialization)
        if error is None:
            priority = self.tree.total() / max(self.tree.num_entries, 1)
            if priority == 0:
                priority = 1.0
        else:
            priority = (abs(error) + self.epsilon) ** self.alpha

        # Add to tree
        data_idx = len(self.data_X)
        self.tree.add(priority, data_idx)

        # Add to data storage
        if len(self.data_X) < self.capacity:
            self.data_X.append(X)
            self.data_y.append(y)
        else:
            # Overwrite oldest
            idx = self.tree.data_pointer
            self.data_X[idx] = X
            self.data_y[idx] = y

    def sample(
        self, batch_size: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Sample batch with prioritized sampling.

        Args:
            batch_size: Number of samples

        Returns:
            batch_X: Input sequences (batch_size, seq_len, features)
            batch_y: Targets (batch_size, horizon, outputs)
            weights: Importance sampling weights (batch_size,)
            indices: Tree indices for updating priorities (batch_size,)
        """
        batch_X = []
        batch_y = []
        weights = []
        indices = []

        # Sample segments
        segment = self.tree.total() / batch_size
        self.beta = min(1.0, self.beta + self.beta_increment)

        # Compute weights then find max for normalization
        # We'll do this in two passes to ensure correct normalization
        raw_weights = []

        for i in range(batch_size):
            # Sample from segment
            a = segment * i
            b = segment * (i + 1)
            value = np.random.uniform(a, b)

            # Get sample
            idx, priority, data_idx = self.tree.get(value)

            # Validate data index — fail loudly on out-of-range rather than wrap
            # silently
            if not 0 <= data_idx < len(self.data_X):
                raise IndexError(
                    f"PER buffer returned out-of-range data_idx={data_idx} "
                    f"(buffer size={len(self.data_X)}, tree_idx={idx}). "
                    f"This indicates a SumTree corruption or sampling at fill < 1."
                )

            # Calculate importance sampling weight with numeric stability
            total = self.tree.total()
            if total == 0:
                prob = 1.0 / max(1, self.tree.num_entries)  # Uniform fallback
            else:
                prob = priority / total
                prob = max(prob, 1e-6)  # Avoid zero probability

            # Compute raw weight
            if self.tree.num_entries == 0:
                weight_raw = 1.0
            else:
                weight_raw = (self.tree.num_entries * prob) ** (-self.beta)
                if not np.isfinite(weight_raw):
                    weight_raw = 1.0  # Fallback

            batch_X.append(self.data_X[data_idx])
            batch_y.append(self.data_y[data_idx])
            raw_weights.append(weight_raw)
            indices.append(idx)

        # Normalize weights so max weight = 1.0
        raw_weights = np.array(raw_weights, dtype=np.float32)
        max_weight = np.max(raw_weights)
        if max_weight > 0 and np.isfinite(max_weight):
            weights = raw_weights / max_weight
        else:
            weights = np.ones_like(raw_weights)

        return (
            np.array(batch_X),
            np.array(batch_y),
            weights,  # Already numpy array
            np.array(indices, dtype=np.int32),
        )

    def update_priorities(self, indices: np.ndarray, errors: np.ndarray):
        """
        Update priorities based on new TD-errors.

        Args:
            indices: Tree indices from sample()
            errors: New prediction errors
        """
        for idx, error in zip(indices, errors, strict=False):
            priority = (abs(error) + self.epsilon) ** self.alpha
            self.tree.update(idx, priority)

    def __len__(self) -> int:
        """Get current buffer size."""
        return self.tree.num_entries


def create_per_dataset_from_buffer(
    buffer: PrioritizedReplayBuffer, batch_size: int, steps_per_epoch: int
) -> tf.data.Dataset:
    """
    Create tf.data.Dataset from PER buffer.

    Args:
        buffer: PrioritizedReplayBuffer
        batch_size: Batch size
        steps_per_epoch: Number of batches per epoch

    Returns:
        tf.data.Dataset yielding (X, y, weights, indices)
    """

    def generator():
        for _ in range(steps_per_epoch):
            X, y, weights, indices = buffer.sample(batch_size)
            yield X, y, weights, indices

    # Infer output shapes from first sample
    X_sample, y_sample, w_sample, i_sample = buffer.sample(min(batch_size, len(buffer)))

    dataset = tf.data.Dataset.from_generator(
        generator,
        output_signature=(
            tf.TensorSpec(shape=X_sample.shape[1:], dtype=tf.float32),
            tf.TensorSpec(shape=y_sample.shape[1:], dtype=tf.float32),
            tf.TensorSpec(shape=(), dtype=tf.float32),
            tf.TensorSpec(shape=(), dtype=tf.int32),
        ),
    )

    return dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)
