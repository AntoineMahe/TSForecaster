"""Learning-rate schedules for the trainers."""

import math

import tensorflow as tf


class WarmupCosineDecay(tf.keras.optimizers.schedules.LearningRateSchedule):
    """Linear warm-up followed by cosine decay to a floor.

    At optimizer step ``s`` (0-based) the rate is ``peak * warm(s) * decay(s)``:

    - ``warm(s) = min(1, (s + 1) / warmup_steps)`` (1 when warmup_steps == 0)
    - ``decay(s) = min_fraction + (1 - min_fraction) * 0.5 * (1 + cos(pi * t))``
      with ``t = clip((s - warmup_steps) / decay_steps, 0, 1)`` (1 when
      decay_steps == 0)

    The rate ramps linearly over ``warmup_steps``, follows a cosine from
    ``peak`` to ``peak * min_fraction`` over ``decay_steps``, then stays
    constant at ``peak * min_fraction``.
    """

    def __init__(
        self,
        peak: float,
        warmup_steps: int,
        decay_steps: int = 0,
        min_fraction: float = 0.0,
    ) -> None:
        """Initialize the schedule.

        Args:
            peak: Peak learning rate (> 0)
            warmup_steps: Linear warm-up length in steps (>= 0)
            decay_steps: Cosine decay length in steps after the warm-up (>= 0)
            min_fraction: Final rate as a fraction of peak, in [0, 1]

        Raises:
            ValueError: Invalid argument, or both step counts are zero
        """
        super().__init__()
        if peak <= 0:
            raise ValueError(f"peak must be > 0, got {peak}")
        if warmup_steps < 0:
            raise ValueError(f"warmup_steps must be >= 0, got {warmup_steps}")
        if decay_steps < 0:
            raise ValueError(f"decay_steps must be >= 0, got {decay_steps}")
        if warmup_steps == 0 and decay_steps == 0:
            raise ValueError("at least one of warmup_steps/decay_steps must be > 0")
        if not 0.0 <= min_fraction <= 1.0:
            raise ValueError(f"min_fraction must be in [0, 1], got {min_fraction}")
        self.peak = peak
        self.warmup_steps = warmup_steps
        self.decay_steps = decay_steps
        self.min_fraction = min_fraction

    def __call__(self, step: tf.Tensor) -> tf.Tensor:
        """Return the learning rate at ``step``."""
        s = tf.cast(step, tf.float32)
        factor = tf.constant(1.0, tf.float32)
        if self.warmup_steps > 0:
            factor *= tf.minimum(1.0, (s + 1.0) / float(self.warmup_steps))
        if self.decay_steps > 0:
            t = tf.clip_by_value(
                (s - float(self.warmup_steps)) / float(self.decay_steps), 0.0, 1.0
            )
            cosine = 0.5 * (1.0 + tf.cos(math.pi * t))
            factor *= self.min_fraction + (1.0 - self.min_fraction) * cosine
        return self.peak * factor

    def get_config(self) -> dict:
        """Return the constructor arguments."""
        return {
            "peak": self.peak,
            "warmup_steps": self.warmup_steps,
            "decay_steps": self.decay_steps,
            "min_fraction": self.min_fraction,
        }
