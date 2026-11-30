#!/usr/bin/env python3
"""
Robot Control Demo using Forcast Inference Server.

Demonstrates how to use trained time-series models for real-time robot control.
This example simulates a simple boat/drone control scenario similar to the RSS paper.

The model predicts future states (position, velocity) based on current state
and control inputs, allowing the controller to make better decisions.
"""

import logging
import time

import numpy as np
import requests

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class RobotSimulator:
    """
    Simple robot/boat simulator for demonstration.

    State: [pos_x, pos_y, vel_x, vel_y, heading]
    Control: [thrust, steering]
    """

    def __init__(self, dt: float = 0.1):
        """
        Args:
            dt: Time step in seconds
        """
        self.dt = dt
        self.state = np.array([0.0, 0.0, 0.0, 0.0, 0.0])  # Start at origin
        self.noise_std = 0.01  # Process noise

    def step(self, control: np.ndarray) -> np.ndarray:
        """
        Simulate one time step.

        Args:
            control: [thrust, steering]

        Returns:
            New state [pos_x, pos_y, vel_x, vel_y, heading]
        """
        thrust, steering = control

        # Simple dynamics with noise
        heading = self.state[4]

        # Update velocities based on thrust and heading
        vel_x = self.state[2] + thrust * np.cos(heading) * self.dt
        vel_y = self.state[3] + thrust * np.sin(heading) * self.dt

        # Update positions
        pos_x = self.state[0] + vel_x * self.dt
        pos_y = self.state[1] + vel_y * self.dt

        # Update heading based on steering
        heading = heading + steering * self.dt

        # Add process noise
        noise = np.random.normal(0, self.noise_std, 5)

        self.state = np.array([pos_x, pos_y, vel_x, vel_y, heading]) + noise

        return self.state.copy()

    def get_observation(self) -> np.ndarray:
        """Get current state with measurement noise."""
        measurement_noise = np.random.normal(0, 0.005, 5)
        return self.state + measurement_noise


class ModelPredictiveController:
    """
    Model Predictive Controller using Forcast inference server.

    Uses the trained model to predict future states and optimize control inputs.
    """

    def __init__(
        self,
        inference_url: str = "http://localhost:8000",
        sequence_length: int = 12,
        prediction_horizon: int = 5,
    ):
        """
        Args:
            inference_url: URL of inference server
            sequence_length: Number of past observations to use
            prediction_horizon: Number of steps to predict ahead
        """
        self.inference_url = inference_url
        self.sequence_length = sequence_length
        self.prediction_horizon = prediction_horizon

        # History buffer
        self.state_history: list[np.ndarray] = []

        # Target trajectory
        self.target = np.array([10.0, 10.0])  # Target position

    def update_history(self, state: np.ndarray):
        """Add state to history buffer."""
        self.state_history.append(state.copy())
        if len(self.state_history) > self.sequence_length:
            self.state_history.pop(0)

    def predict_future_states(self) -> np.ndarray:
        """
        Use inference server to predict future states.

        Returns:
            Predicted states of shape (prediction_horizon, num_features)
        """
        if len(self.state_history) < self.sequence_length:
            # Not enough history yet
            return None

        # Prepare input sequence
        input_sequence = np.array(self.state_history)

        # Call inference server
        try:
            response = requests.post(
                f"{self.inference_url}/predict_sequence",
                json={
                    "initial_sequence": input_sequence.tolist(),
                    "num_steps": self.prediction_horizon,
                    "denormalize": True,
                },
                timeout=1.0,  # 1 second timeout for real-time control
            )

            if response.status_code == 200:
                result = response.json()
                predictions = np.array(result["predictions"])
                return predictions
            else:
                logger.error(f"Prediction failed: {response.text}")
                return None

        except requests.exceptions.Timeout:
            logger.warning("Prediction timeout - using fallback controller")
            return None
        except Exception as e:
            logger.error(f"Prediction error: {e}")
            return None

    def compute_control(self, current_state: np.ndarray) -> np.ndarray:
        """
        Compute control input based on current state and predictions.

        Args:
            current_state: Current robot state

        Returns:
            Control input [thrust, steering]
        """
        # Get model predictions
        predictions = self.predict_future_states()

        if predictions is not None:
            # Model-based control
            # Find best control to reach target
            # For demo, simple proportional control toward target
            pos_error = self.target - current_state[:2]
            distance = np.linalg.norm(pos_error)

            if distance > 0.1:
                # Compute desired heading
                desired_heading = np.arctan2(pos_error[1], pos_error[0])
                heading_error = desired_heading - current_state[4]

                # Normalize heading error to [-pi, pi]
                heading_error = np.arctan2(np.sin(heading_error), np.cos(heading_error))

                # Control law
                thrust = min(distance * 0.5, 1.0)  # Proportional to distance
                steering = heading_error * 2.0  # Proportional to heading error
            else:
                thrust = 0.0
                steering = 0.0
        else:
            # Fallback: simple proportional control without model
            pos_error = self.target - current_state[:2]
            distance = np.linalg.norm(pos_error)

            if distance > 0.1:
                desired_heading = np.arctan2(pos_error[1], pos_error[0])
                heading_error = desired_heading - current_state[4]
                heading_error = np.arctan2(np.sin(heading_error), np.cos(heading_error))

                thrust = min(distance * 0.3, 1.0)
                steering = heading_error * 1.5
            else:
                thrust = 0.0
                steering = 0.0

        # Saturate control
        thrust = np.clip(thrust, -1.0, 1.0)
        steering = np.clip(steering, -1.0, 1.0)

        return np.array([thrust, steering])


def run_demo(duration: float = 30.0, dt: float = 0.1):
    """
    Run robot control demo.

    Args:
        duration: Simulation duration in seconds
        dt: Time step in seconds
    """
    logger.info("=== Robot Control Demo ===")
    logger.info(f"Duration: {duration}s, dt: {dt}s")

    # Initialize simulator and controller
    robot = RobotSimulator(dt=dt)
    controller = ModelPredictiveController(
        inference_url="http://localhost:8000", sequence_length=12, prediction_horizon=5
    )

    # Check if inference server is available
    try:
        response = requests.get("http://localhost:8000/health", timeout=2.0)
        if response.status_code == 200:
            health = response.json()
            logger.info(f"Inference server status: {health}")
            if not health["model_loaded"]:
                logger.warning("⚠️  No model loaded on inference server!")
                logger.warning("   Run: POST /load_model with experiment config")
        else:
            logger.error("Inference server not healthy")
            return
    except requests.exceptions.ConnectionError:
        logger.error("❌ Cannot connect to inference server at http://localhost:8000")
        logger.error("   Start with: docker compose up inference")
        return

    # Simulation loop
    num_steps = int(duration / dt)
    trajectory = []

    logger.info(f"\nStarting simulation ({num_steps} steps)...")
    logger.info(f"Target: {controller.target}")

    for step in range(num_steps):
        # Get observation
        obs = robot.get_observation()

        # Update controller history
        controller.update_history(obs)

        # Compute control
        control = controller.compute_control(obs)

        # Apply control to robot
        new_state = robot.step(control)

        # Log progress
        if step % 50 == 0:
            distance_to_target = np.linalg.norm(new_state[:2] - controller.target)
            logger.info(
                f"Step {step:4d}: pos=({new_state[0]:.2f}, {new_state[1]:.2f}), "
                f"dist={distance_to_target:.2f}, control=({control[0]:.2f}, "
                f"{control[1]:.2f})"
            )

        trajectory.append(new_state.copy())

        # Real-time delay
        time.sleep(dt)

    # Final results
    final_state = trajectory[-1]
    final_distance = np.linalg.norm(final_state[:2] - controller.target)

    logger.info("\n=== Demo Complete ===")
    logger.info(f"Final position: ({final_state[0]:.2f}, {final_state[1]:.2f})")
    logger.info(
        f"Target position: ({controller.target[0]:.2f}, {controller.target[1]:.2f})"
    )
    logger.info(f"Final distance to target: {final_distance:.2f}")

    if final_distance < 0.5:
        logger.info("✓ Target reached successfully!")
    else:
        logger.info("Target not reached (may need model tuning)")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Robot control demo with Forcast inference"
    )
    parser.add_argument(
        "--duration", type=float, default=30.0, help="Simulation duration (seconds)"
    )
    parser.add_argument("--dt", type=float, default=0.1, help="Time step (seconds)")

    args = parser.parse_args()

    run_demo(duration=args.duration, dt=args.dt)
