#!/usr/bin/env python3
"""
Test power monitoring functionality.

Tests GPU/CPU metrics collection, energy tracking, and integration with training.
"""

import sys
import os
from pathlib import Path
import unittest
import time
import tempfile

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from monitoring.power_metrics import PowerMetrics
from prometheus_client import CollectorRegistry


class TestPowerMetrics(unittest.TestCase):
    """Test power monitoring functionality."""

    def test_power_metrics_initialization(self):
        """Test that PowerMetrics can be initialized."""
        print("\nTest 1: PowerMetrics Initialization")
        print("=" * 70)

        # Use custom registry for test isolation
        registry = CollectorRegistry()
        power_metrics = PowerMetrics(
            experiment_name="test_experiment",
            model_type="MLP",
            product="test_product",
            registry=registry
        )

        self.assertIsNotNone(power_metrics)
        self.assertEqual(power_metrics.experiment_name, "test_experiment")
        self.assertEqual(power_metrics.model_type, "MLP")
        self.assertEqual(power_metrics.product, "test_product")
        self.assertFalse(power_metrics.monitoring)

        print("✓ PowerMetrics initialized successfully")

    def test_gpu_metrics_collection(self):
        """Test GPU metrics collection (may return empty if no GPU)."""
        print("\nTest 2: GPU Metrics Collection")
        print("=" * 70)

        registry = CollectorRegistry()
        power_metrics = PowerMetrics(experiment_name="test_gpu", registry=registry)
        gpu_metrics = power_metrics._get_gpu_metrics()

        print(f"✓ GPU metrics collected: {len(gpu_metrics)} GPUs found")

        if gpu_metrics:
            for gpu_id, metrics in gpu_metrics.items():
                print(f"  GPU {gpu_id}:")
                print(f"    Power: {metrics['power_watts']:.1f} W")
                print(f"    Utilization: {metrics['utilization']:.1f}%")
                print(f"    Memory: {metrics['memory_used_mb']:.0f} / {metrics['memory_total_mb']:.0f} MB")
                print(f"    Temperature: {metrics['temperature']:.1f}°C")

                # Validate metrics structure
                self.assertIn('power_watts', metrics)
                self.assertIn('utilization', metrics)
                self.assertIn('memory_used_mb', metrics)
                self.assertIn('memory_total_mb', metrics)
                self.assertIn('temperature', metrics)

                # Validate reasonable values
                self.assertGreaterEqual(metrics['power_watts'], 0)
                self.assertGreaterEqual(metrics['utilization'], 0)
                self.assertLessEqual(metrics['utilization'], 100)
        else:
            print("  (No GPUs detected - nvidia-smi not available)")

    def test_cpu_metrics_collection(self):
        """Test CPU metrics collection."""
        print("\nTest 3: CPU Metrics Collection")
        print("=" * 70)

        registry = CollectorRegistry()
        power_metrics = PowerMetrics(experiment_name="test_cpu", registry=registry)
        cpu_metrics = power_metrics._get_cpu_metrics()

        print(f"✓ CPU metrics collected")
        print(f"  Number of cores: {len(cpu_metrics['per_core_utilization'])}")
        print(f"  Average utilization: {cpu_metrics['avg_utilization']:.1f}%")
        print(f"  Estimated power: {cpu_metrics['power_watts']:.1f} W")

        # Validate metrics structure
        self.assertIn('per_core_utilization', cpu_metrics)
        self.assertIn('avg_utilization', cpu_metrics)
        self.assertIn('power_watts', cpu_metrics)

        # Validate reasonable values
        self.assertGreater(len(cpu_metrics['per_core_utilization']), 0)
        self.assertGreaterEqual(cpu_metrics['avg_utilization'], 0)
        self.assertLessEqual(cpu_metrics['avg_utilization'], 100)
        self.assertGreaterEqual(cpu_metrics['power_watts'], 0)

    def test_monitoring_start_stop(self):
        """Test starting and stopping power monitoring."""
        print("\nTest 4: Monitoring Start/Stop")
        print("=" * 70)

        registry = CollectorRegistry()
        power_metrics = PowerMetrics(experiment_name="test_monitoring", registry=registry)

        # Start monitoring
        power_metrics.start_monitoring()
        self.assertTrue(power_metrics.monitoring)
        self.assertIsNotNone(power_metrics.monitor_thread)
        print("✓ Monitoring started")

        # Let it run for a bit
        time.sleep(2)

        # Stop monitoring
        power_metrics.stop_monitoring()
        self.assertFalse(power_metrics.monitoring)
        print("✓ Monitoring stopped")

    def test_energy_tracking(self):
        """Test cumulative energy tracking."""
        print("\nTest 5: Energy Tracking")
        print("=" * 70)

        registry = CollectorRegistry()
        power_metrics = PowerMetrics(
            experiment_name="test_energy",
            update_interval=0.5,  # Fast updates for test
            registry=registry
        )

        # Start monitoring
        power_metrics.start_monitoring()

        # Run for 3 seconds
        time.sleep(3)

        # Stop monitoring
        power_metrics.stop_monitoring()

        # Check that energy was accumulated
        self.assertGreater(power_metrics.cumulative_joules, 0)
        print(f"✓ Cumulative energy: {power_metrics.cumulative_joules:.2f} joules")
        print(f"  ({power_metrics.cumulative_joules / 3_600_000:.6f} kWh)")

    def test_samples_processed_tracking(self):
        """Test tracking samples processed for efficiency calculation."""
        print("\nTest 6: Samples Processed Tracking")
        print("=" * 70)

        registry = CollectorRegistry()
        power_metrics = PowerMetrics(experiment_name="test_samples", registry=registry)
        power_metrics.start_monitoring()

        # Simulate processing batches
        for i in range(10):
            power_metrics.update_samples_processed(32)  # 32 samples per batch
            time.sleep(0.1)

        power_metrics.stop_monitoring()

        # Get total samples
        total_samples = power_metrics.total_samples_processed.labels(**power_metrics.labels)._value.get()
        self.assertEqual(total_samples, 320)  # 10 batches × 32 samples

        print(f"✓ Total samples processed: {total_samples}")
        print(f"  Energy consumed: {power_metrics.cumulative_joules:.2f} joules")

        if power_metrics.cumulative_joules > 0:
            efficiency = total_samples / power_metrics.cumulative_joules
            print(f"  Efficiency: {efficiency:.2f} samples/joule")

    def test_power_report_generation(self):
        """Test generating power consumption report."""
        print("\nTest 7: Power Report Generation")
        print("=" * 70)

        registry = CollectorRegistry()
        power_metrics = PowerMetrics(experiment_name="test_report", registry=registry)
        power_metrics.start_monitoring()

        # Simulate some work
        for i in range(5):
            power_metrics.update_samples_processed(64)
            time.sleep(0.2)

        power_metrics.stop_monitoring()

        # Generate report
        report = power_metrics.get_power_report()

        # Validate report structure
        self.assertIn('experiment', report)
        self.assertIn('duration_hours', report)
        self.assertIn('cumulative_energy_kwh', report)
        self.assertIn('gpu', report)
        self.assertIn('cpu', report)
        self.assertIn('efficiency', report)

        print("✓ Power report generated successfully")
        print(f"  Experiment: {report['experiment']}")
        print(f"  Duration: {report['duration_seconds']:.2f}s")
        print(f"  Energy: {report['cumulative_energy_kwh']:.6f} kWh")
        print(f"  Samples: {report['efficiency']['total_samples']}")

        # Print full report
        power_metrics.print_power_report()


def run_tests():
    """Run all tests."""
    # Create test suite
    suite = unittest.TestLoader().loadTestsFromTestCase(TestPowerMetrics)

    # Run tests
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)

    # Print summary
    print("\n" + "=" * 70)
    print("TEST SUMMARY")
    print("=" * 70)
    print(f"Tests run: {result.testsRun}")
    print(f"Successes: {result.testsRun - len(result.failures) - len(result.errors)}")
    print(f"Failures: {len(result.failures)}")
    print(f"Errors: {len(result.errors)}")
    print("=" * 70)

    return result.wasSuccessful()


if __name__ == '__main__':
    success = run_tests()
    sys.exit(0 if success else 1)
