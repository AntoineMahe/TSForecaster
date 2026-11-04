#!/usr/bin/env python3
"""
Power consumption monitoring for GPU and CPU during training.

Tracks:
- GPU power draw (watts) via nvidia-smi
- GPU utilization, memory, temperature
- CPU power estimation based on utilization
- Cumulative energy consumption (kWh)
- Power efficiency metrics (samples/joule)

Metrics are exposed via Prometheus for Grafana visualization.
"""

import logging
import subprocess
import threading
import time

import psutil
from prometheus_client import CollectorRegistry, Counter, Gauge, push_to_gateway

logger = logging.getLogger(__name__)


class PowerMetrics:
    """
    Power consumption metrics for training experiments.

    Collects GPU and CPU power metrics in a background thread and
    exposes them via Prometheus.

    Usage:
        power_metrics = PowerMetrics(experiment_name="lstm_experiment")
        power_metrics.start_monitoring()

        # Training happens...

        power_metrics.stop_monitoring()
        report = power_metrics.get_power_report()
    """

    def __init__(
        self,
        experiment_name: str,
        model_type: str = "unknown",
        product: str = "unknown",
        update_interval: float = 1.0,
        pushgateway_url: str = "pushgateway:9091",
    ):
        """
        Initialize power metrics.

        Args:
            experiment_name: Unique experiment identifier
            model_type: Model architecture name
            product: Data product name
            update_interval: How often to collect metrics (seconds)
            pushgateway_url: Pushgateway URL for pushing metrics
        """
        self.experiment_name = experiment_name
        self.model_type = model_type
        self.product = product
        self.update_interval = update_interval
        self.pushgateway_url = pushgateway_url

        # Create custom registry for this experiment
        self.registry = CollectorRegistry()

        # Common labels
        self.labels = {
            "experiment": experiment_name,
            "model": model_type,
            "product": product,
        }

        # Monitoring thread control
        self.monitoring = False
        self.monitor_thread = None
        self.start_time = None
        self.cumulative_joules = 0.0

        # GPU power metrics (per GPU)
        self.gpu_power_watts = Gauge(
            "tsforecaster_gpu_power_watts",
            "Current GPU power consumption in watts",
            labelnames=["experiment", "model", "product", "gpu_id"],
            registry=self.registry,
        )

        self.gpu_utilization_percent = Gauge(
            "tsforecaster_gpu_utilization_percent",
            "GPU utilization percentage",
            labelnames=["experiment", "model", "product", "gpu_id"],
            registry=self.registry,
        )

        self.gpu_memory_used_mb = Gauge(
            "tsforecaster_gpu_memory_used_mb",
            "GPU memory used in megabytes",
            labelnames=["experiment", "model", "product", "gpu_id"],
            registry=self.registry,
        )

        self.gpu_memory_total_mb = Gauge(
            "tsforecaster_gpu_memory_total_mb",
            "Total GPU memory in megabytes",
            labelnames=["experiment", "model", "product", "gpu_id"],
            registry=self.registry,
        )

        self.gpu_temperature_celsius = Gauge(
            "tsforecaster_gpu_temperature_celsius",
            "GPU temperature in Celsius",
            labelnames=["experiment", "model", "product", "gpu_id"],
            registry=self.registry,
        )

        # CPU power metrics
        self.cpu_utilization_percent = Gauge(
            "tsforecaster_cpu_utilization_percent",
            "CPU utilization percentage per core",
            labelnames=["experiment", "model", "product", "core_id"],
            registry=self.registry,
        )

        self.cpu_power_watts = Gauge(
            "tsforecaster_cpu_power_watts",
            "Estimated CPU power consumption in watts",
            labelnames=list(self.labels.keys()),
            registry=self.registry,
        )

        # Aggregate power metrics
        self.total_power_watts = Gauge(
            "tsforecaster_total_power_watts",
            "Total system power consumption estimate (GPU + CPU)",
            labelnames=list(self.labels.keys()),
            registry=self.registry,
        )

        self.cumulative_energy_kwh = Gauge(
            "tsforecaster_cumulative_energy_kwh",
            "Cumulative energy consumed since monitoring started (kWh)",
            labelnames=list(self.labels.keys()),
            registry=self.registry,
        )

        self.cumulative_energy_joules = Counter(
            "tsforecaster_cumulative_energy_joules_total",
            "Cumulative energy consumed in joules (total)",
            labelnames=list(self.labels.keys()),
            registry=self.registry,
        )

        # Power efficiency metric
        self.power_efficiency_samples_per_joule = Gauge(
            "tsforecaster_power_efficiency_samples_per_joule",
            "Power efficiency in samples processed per joule",
            labelnames=list(self.labels.keys()),
            registry=self.registry,
        )

        # Sample throughput (for efficiency calculation)
        self.total_samples_processed = Counter(
            "tsforecaster_total_samples_processed",
            "Total samples processed during training",
            labelnames=list(self.labels.keys()),
            registry=self.registry,
        )

        logger.info(f"Power metrics initialized for experiment: {experiment_name}")

    def _get_gpu_metrics(self) -> dict[str, dict]:
        """
        Get GPU metrics using nvidia-smi.

        Returns:
            Dictionary mapping GPU ID to metrics dict
            {
                '0': {
                    'power_watts': 180.5,
                    'utilization': 87,
                    'memory_used_mb': 8192,
                    'memory_total_mb': 11264,
                    'temperature': 68
                },
                ...
            }
        """
        try:
            result = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=index,power.draw,utilization.gpu,memory.used,memory.total,temperature.gpu",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=5,
            )

            if result.returncode != 0:
                logger.debug(f"nvidia-smi failed: {result.stderr}")
                return {}

            metrics = {}
            for line in result.stdout.strip().split("\n"):
                if not line:
                    continue

                try:
                    parts = [p.strip() for p in line.split(",")]
                    gpu_id = parts[0]

                    metrics[gpu_id] = {
                        "power_watts": float(parts[1]) if parts[1] != "[N/A]" else 0.0,
                        "utilization": float(parts[2]) if parts[2] != "[N/A]" else 0.0,
                        "memory_used_mb": float(parts[3])
                        if parts[3] != "[N/A]"
                        else 0.0,
                        "memory_total_mb": float(parts[4])
                        if parts[4] != "[N/A]"
                        else 0.0,
                        "temperature": float(parts[5]) if parts[5] != "[N/A]" else 0.0,
                    }
                except (ValueError, IndexError) as e:
                    logger.debug(f"Error parsing GPU line '{line}': {e}")
                    continue

            return metrics

        except subprocess.TimeoutExpired:
            logger.warning("nvidia-smi timed out")
            return {}
        except FileNotFoundError:
            logger.debug("nvidia-smi not found (no GPU or NVIDIA drivers)")
            return {}
        except Exception as e:
            logger.warning(f"Failed to get GPU metrics: {e}")
            return {}

    def _get_cpu_metrics(self) -> dict:
        """
        Get CPU metrics using psutil.

        Returns:
            Dictionary with CPU metrics:
            {
                'per_core_utilization': [12.5, 23.1, ...],
                'avg_utilization': 18.3,
                'power_watts': 45.2  (estimated)
            }
        """
        try:
            # Per-core utilization
            per_core = psutil.cpu_percent(interval=0.1, percpu=True)

            # Average utilization
            avg_util = sum(per_core) / len(per_core) if per_core else 0.0

            # Estimate CPU power consumption
            # Typical CPU TDP ranges: 65W (laptop) to 150W (high-end desktop)
            # Scale linearly with utilization (rough estimate)
            estimated_tdp = 95.0  # Watts (typical desktop CPU)
            estimated_power = (avg_util / 100.0) * estimated_tdp

            return {
                "per_core_utilization": per_core,
                "avg_utilization": avg_util,
                "power_watts": estimated_power,
            }

        except Exception as e:
            logger.warning(f"Failed to get CPU metrics: {e}")
            return {
                "per_core_utilization": [],
                "avg_utilization": 0.0,
                "power_watts": 0.0,
            }

    def _monitoring_loop(self):
        """Background thread for continuous metrics collection."""
        logger.info("Power monitoring started")
        last_update_time = time.time()

        while self.monitoring:
            try:
                current_time = time.time()
                elapsed = current_time - last_update_time

                # Collect GPU metrics
                gpu_metrics = self._get_gpu_metrics()
                total_gpu_power = 0.0

                for gpu_id, metrics in gpu_metrics.items():
                    labels = {**self.labels, "gpu_id": gpu_id}

                    self.gpu_power_watts.labels(**labels).set(metrics["power_watts"])
                    self.gpu_utilization_percent.labels(**labels).set(
                        metrics["utilization"]
                    )
                    self.gpu_memory_used_mb.labels(**labels).set(
                        metrics["memory_used_mb"]
                    )
                    self.gpu_memory_total_mb.labels(**labels).set(
                        metrics["memory_total_mb"]
                    )
                    self.gpu_temperature_celsius.labels(**labels).set(
                        metrics["temperature"]
                    )

                    total_gpu_power += metrics["power_watts"]

                # Collect CPU metrics
                cpu_metrics = self._get_cpu_metrics()

                for core_id, util in enumerate(cpu_metrics["per_core_utilization"]):
                    labels = {**self.labels, "core_id": str(core_id)}
                    self.cpu_utilization_percent.labels(**labels).set(util)

                self.cpu_power_watts.labels(**self.labels).set(
                    cpu_metrics["power_watts"]
                )

                # Calculate total power
                total_power = total_gpu_power + cpu_metrics["power_watts"]
                self.total_power_watts.labels(**self.labels).set(total_power)

                # Update cumulative energy (power × time)
                # Energy (joules) = Power (watts) × Time (seconds)
                energy_joules = total_power * elapsed
                self.cumulative_joules += energy_joules
                self.cumulative_energy_joules.labels(**self.labels).inc(energy_joules)

                # Convert to kWh (1 kWh = 3,600,000 joules)
                cumulative_kwh = self.cumulative_joules / 3_600_000
                self.cumulative_energy_kwh.labels(**self.labels).set(cumulative_kwh)

                # Update timing
                last_update_time = current_time

                # Sleep until next update
                time.sleep(self.update_interval)

            except Exception as e:
                logger.error(f"Error in power monitoring loop: {e}")
                time.sleep(self.update_interval)

        logger.info("Power monitoring stopped")

    def start_monitoring(self):
        """Start background power monitoring thread."""
        if self.monitoring:
            logger.warning("Power monitoring already running")
            return

        self.monitoring = True
        self.start_time = time.time()
        self.cumulative_joules = 0.0

        self.monitor_thread = threading.Thread(
            target=self._monitoring_loop,
            daemon=True,
            name=f"PowerMonitor-{self.experiment_name}",
        )
        self.monitor_thread.start()

        logger.info("Power monitoring thread started")

    def stop_monitoring(self):
        """Stop background power monitoring thread."""
        if not self.monitoring:
            logger.warning("Power monitoring not running")
            return

        self.monitoring = False

        if self.monitor_thread and self.monitor_thread.is_alive():
            self.monitor_thread.join(timeout=5)

        logger.info("Power monitoring stopped")

    def push(self):
        """
        Push current metrics to Pushgateway.

        This should be called periodically during training (e.g., after each epoch).
        Metrics persist in Pushgateway even after training completes.
        """
        try:
            push_to_gateway(
                self.pushgateway_url,
                job="tsforecaster_power",
                registry=self.registry,
                grouping_key=self.labels,
            )
            logger.debug(f"Pushed power metrics to {self.pushgateway_url}")
        except Exception as e:
            logger.warning(f"Failed to push power metrics to Pushgateway: {e}")

    def update_samples_processed(self, num_samples: int):
        """
        Update total samples processed (for efficiency calculation).

        Args:
            num_samples: Number of samples processed in this batch
        """
        self.total_samples_processed.labels(**self.labels).inc(num_samples)

        # Update power efficiency metric
        total_samples = self.total_samples_processed.labels(**self.labels)._value.get()
        if self.cumulative_joules > 0:
            efficiency = total_samples / self.cumulative_joules
            self.power_efficiency_samples_per_joule.labels(**self.labels).set(
                efficiency
            )

    def get_power_report(self) -> dict:
        """
        Generate a power consumption report.

        Returns:
            Dictionary with power statistics
        """
        duration_seconds = time.time() - self.start_time if self.start_time else 0.0
        duration_hours = duration_seconds / 3600.0

        # Get current GPU metrics
        gpu_metrics = self._get_gpu_metrics()
        gpu_stats = {
            "num_gpus": len(gpu_metrics),
            "avg_power_watts": sum(m["power_watts"] for m in gpu_metrics.values())
            / max(len(gpu_metrics), 1),
            "total_power_watts": sum(m["power_watts"] for m in gpu_metrics.values()),
            "avg_utilization": sum(m["utilization"] for m in gpu_metrics.values())
            / max(len(gpu_metrics), 1),
            "avg_temperature": sum(m["temperature"] for m in gpu_metrics.values())
            / max(len(gpu_metrics), 1),
        }

        # Get current CPU metrics
        cpu_metrics = self._get_cpu_metrics()

        # Calculate totals
        cumulative_kwh = self.cumulative_joules / 3_600_000
        avg_power_watts = (
            (self.cumulative_joules / duration_seconds) if duration_seconds > 0 else 0.0
        )

        # Get total samples (if tracked)
        try:
            total_samples = self.total_samples_processed.labels(
                **self.labels
            )._value.get()
        except Exception:
            total_samples = 0

        efficiency = (
            total_samples / self.cumulative_joules
            if self.cumulative_joules > 0
            else 0.0
        )

        return {
            "experiment": self.experiment_name,
            "duration_hours": duration_hours,
            "duration_seconds": duration_seconds,
            "cumulative_energy_kwh": cumulative_kwh,
            "cumulative_energy_joules": self.cumulative_joules,
            "avg_power_watts": avg_power_watts,
            "gpu": gpu_stats,
            "cpu": {
                "avg_utilization": cpu_metrics["avg_utilization"],
                "power_watts": cpu_metrics["power_watts"],
            },
            "efficiency": {
                "samples_per_joule": efficiency,
                "joules_per_sample": 1.0 / efficiency if efficiency > 0 else 0.0,
                "total_samples": total_samples,
            },
        }

    def print_power_report(self):
        """Print formatted power consumption report."""
        report = self.get_power_report()

        print("\n" + "=" * 70)
        print(f"Power Consumption Report: {report['experiment']}")
        print("=" * 70)
        print(
            f"Duration: {report['duration_hours']:.2f} hours "
            f"({report['duration_seconds']:.1f}s)"
        )
        print()
        print("GPU Metrics:")
        print(f"  Number of GPUs: {report['gpu']['num_gpus']}")
        print(f"  Average power: {report['gpu']['avg_power_watts']:.1f} W")
        print(f"  Total GPU power: {report['gpu']['total_power_watts']:.1f} W")
        print(f"  Average utilization: {report['gpu']['avg_utilization']:.1f}%")
        print(f"  Average temperature: {report['gpu']['avg_temperature']:.1f}°C")
        print()
        print("CPU Metrics:")
        print(f"  Average utilization: {report['cpu']['avg_utilization']:.1f}%")
        print(f"  Estimated power: {report['cpu']['power_watts']:.1f} W")
        print()
        print("Total Energy:")
        print(f"  Cumulative: {report['cumulative_energy_kwh']:.4f} kWh")
        print(f"  Average power: {report['avg_power_watts']:.1f} W")
        print()
        if report["efficiency"]["total_samples"] > 0:
            print("Efficiency:")
            print(f"  Samples processed: {report['efficiency']['total_samples']:,}")
            print(f"  Samples/joule: {report['efficiency']['samples_per_joule']:.2f}")
            print(f"  Joules/sample: {report['efficiency']['joules_per_sample']:.4f}")
        print("=" * 70 + "\n")
