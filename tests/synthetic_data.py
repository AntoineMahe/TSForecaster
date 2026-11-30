#!/usr/bin/env python3
"""
Synthetic time-series data generator for convergence testing.

Generates predictable multi-sinusoidal data to verify that models can learn.
"""

import numpy as np


class SyntheticTimeSeriesGenerator:
    """
    Generate synthetic time-series data from multiple sinusoids.

    The generated data is highly predictable and should be easy to learn,
    allowing us to verify that model architecture and training converge properly.
    """

    def __init__(
        self,
        frequencies: list[float] | None = None,
        amplitudes: list[float] | None = None,
        phases: list[float] | None = None,
        noise_std: float = 0.0,
        trend: float = 0.0,
        seed: int | None = 42,
    ):
        """
        Initialize synthetic data generator.

        Args:
            frequencies: List of frequencies for sinusoids (cycles per timestep)
            amplitudes: List of amplitudes for each sinusoid
            phases: List of phase shifts for each sinusoid (in radians)
            noise_std: Standard deviation of Gaussian noise to add
            trend: Linear trend coefficient (value per timestep)
            seed: Random seed for reproducibility
        """
        if frequencies is None:
            frequencies = [0.05, 0.1, 0.2]
        if amplitudes is None:
            amplitudes = [1.0, 0.5, 0.3]
        if phases is None:
            phases = [0.0, np.pi / 4, np.pi / 2]

        assert len(frequencies) == len(amplitudes) == len(phases), (
            "frequencies, amplitudes, and phases must have same length"
        )

        self.frequencies = np.array(frequencies)
        self.amplitudes = np.array(amplitudes)
        self.phases = np.array(phases)
        self.noise_std = noise_std
        self.trend = trend
        self.seed = seed

        if seed is not None:
            np.random.seed(seed)

    def generate(self, num_timesteps: int, num_features: int = 5) -> np.ndarray:
        """
        Generate synthetic time-series data.

        Args:
            num_timesteps: Number of timesteps to generate
            num_features: Number of features (columns)

        Returns:
            Array of shape (num_timesteps, num_features)
        """
        t = np.arange(num_timesteps)
        data = np.zeros((num_timesteps, num_features))

        # Generate base signal from sum of sinusoids
        base_signal = np.zeros(num_timesteps)
        for freq, amp, phase in zip(
            self.frequencies, self.amplitudes, self.phases, strict=True
        ):
            base_signal += amp * np.sin(2 * np.pi * freq * t + phase)

        # Add linear trend
        if self.trend != 0:
            base_signal += self.trend * t

        # Create variations for each feature
        for i in range(num_features):
            # Each feature is a slightly different combination
            feature_signal = base_signal.copy()

            # Add feature-specific variation (different phase/amplitude)
            feature_phase = i * np.pi / num_features
            feature_amp = 1.0 + (i * 0.1)  # Slight amplitude variation

            for freq, amp, phase in zip(
                self.frequencies, self.amplitudes, self.phases, strict=True
            ):
                feature_signal += (feature_amp * amp * 0.2) * np.sin(
                    2 * np.pi * freq * t + phase + feature_phase
                )

            # Add noise if specified
            if self.noise_std > 0:
                noise = np.random.normal(0, self.noise_std, num_timesteps)
                feature_signal += noise

            data[:, i] = feature_signal

        return data

    def generate_with_target(
        self, num_timesteps: int, num_features: int = 5, target_feature_idx: int = 0
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Generate data and separate into features and target.

        Args:
            num_timesteps: Number of timesteps
            num_features: Number of features
            target_feature_idx: Which feature to use as target

        Returns:
            Tuple of (data, target) where target is the specified feature column
        """
        data = self.generate(num_timesteps, num_features)
        target = data[:, target_feature_idx : target_feature_idx + 1]
        return data, target


def create_easy_pattern(num_timesteps: int = 1000) -> np.ndarray:
    """
    Create an easy-to-learn pattern: single slow sinusoid with minimal noise.

    Perfect for quick convergence testing.
    """
    generator = SyntheticTimeSeriesGenerator(
        frequencies=[0.02],  # Very slow oscillation
        amplitudes=[1.0],
        phases=[0.0],
        noise_std=0.01,  # Minimal noise
        trend=0.0,
    )
    return generator.generate(num_timesteps, num_features=5)


def create_medium_pattern(num_timesteps: int = 1000) -> np.ndarray:
    """
    Create a moderate difficulty pattern: multiple sinusoids with some noise.

    Good for standard convergence testing.
    """
    generator = SyntheticTimeSeriesGenerator(
        frequencies=[0.05, 0.1, 0.15],
        amplitudes=[1.0, 0.5, 0.3],
        phases=[0.0, np.pi / 4, np.pi / 2],
        noise_std=0.05,  # Some noise
        trend=0.001,  # Slight trend
    )
    return generator.generate(num_timesteps, num_features=5)


def create_hard_pattern(num_timesteps: int = 1000) -> np.ndarray:
    """
    Create a difficult pattern: many frequencies with significant noise.

    Challenging for model capacity testing.
    """
    generator = SyntheticTimeSeriesGenerator(
        frequencies=[0.03, 0.07, 0.12, 0.18, 0.25],
        amplitudes=[1.0, 0.7, 0.5, 0.3, 0.2],
        phases=[0.0, np.pi / 6, np.pi / 4, np.pi / 3, np.pi / 2],
        noise_std=0.1,  # Significant noise
        trend=0.002,
    )
    return generator.generate(num_timesteps, num_features=5)


if __name__ == "__main__":
    """Visualize the synthetic patterns."""
    import matplotlib.pyplot as plt

    # Generate patterns
    easy = create_easy_pattern(500)
    medium = create_medium_pattern(500)
    hard = create_hard_pattern(500)

    # Plot
    fig, axes = plt.subplots(3, 1, figsize=(12, 10))

    axes[0].plot(easy[:, 0], label="Feature 0")
    axes[0].set_title("Easy Pattern: Single slow sinusoid")
    axes[0].legend()
    axes[0].grid(True)

    axes[1].plot(medium[:, 0], label="Feature 0")
    axes[1].set_title("Medium Pattern: Multiple sinusoids + noise")
    axes[1].legend()
    axes[1].grid(True)

    axes[2].plot(hard[:, 0], label="Feature 0")
    axes[2].set_title("Hard Pattern: Many frequencies + noise")
    axes[2].legend()
    axes[2].grid(True)

    plt.tight_layout()
    plt.savefig("synthetic_patterns.png", dpi=150)
    print("Saved visualization to synthetic_patterns.png")
