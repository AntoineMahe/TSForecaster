# RSS Paper Reproduction Experiment Plan

## Overview
This document outlines the plan for reproducing RSS-2020 paper results with a robust, resumable experiment framework that can handle interruptions and long training runs.

## RSS Paper Configuration (from Deep-Model-Identification-Toolbox)

### Training Parameters
- **Iterations**: 10,000 training steps
- **Sequence length (used_points)**: 12 timesteps
- **Prediction horizon (pred_points)**: 1 step
- **Batch size**: 64
- **Validation batch size**: 10,000
- **Test batch size**: 10,000
- **Learning rate**: 0.001
- **Dropout**: 0.1
- **Trajectory length**: 20 steps (for multi-step evaluation)

### Data Configuration
- **Input dimensions**: 5 features (from HDF5: vx, vy, vz, x, y - boat states)
- **Output dimensions**: 3 features (predict subset of states)
- **Reader mode**: seq2seq (continuous RNN with state persistence)
- **Timestamp handling**: Index 0 (removed from features)
- **Continuity column**: Handled for trajectory boundaries

### Models to Test
From `scripts/model_search_*.sh`:
- RNN variants (different hidden sizes, layers)
- LSTM variants
- GRU variants
- CNN variants
- Attention variants

### Validation Setup
- **Runs per configuration**: 3 (run_max=2 → runs 0,1,2)
- **Cross-validation**: Multiple runs for statistical significance
- **Metrics**: Single-step and multi-step RMSE/MAE

## Critical Requirements for Long Experiments

### 1. Experiment Resumption Framework

**Problem**: Training can be interrupted by:
- System crashes
- Out of memory errors
- Power outages
- Manual stops for priority tasks
- Container restarts

**Solution**: Stateful checkpointing system

#### A. Enhanced Checkpoint State
Current checkpointing saves:
- ✅ Model weights
- ✅ Optimizer state
- ✅ Global step counter
- ✅ Config JSON

Need to add:
- ❌ Training epoch number
- ❌ Best validation loss
- ❌ Epochs without improvement (for early stopping)
- ❌ Learning rate schedule state
- ❌ Random seed state (NumPy, TensorFlow)
- ❌ Data iterator position (for continuous RNN)
- ❌ Experiment metadata (start time, total time, interruptions)

#### B. Checkpoint Frequency
- Save every N epochs (configurable, default: 5)
- Save on validation improvement (already implemented)
- Save on interruption signals (SIGTERM, SIGINT)
- Keep last K checkpoints (already: max_to_keep=3)

#### C. Automatic Resume on Restart
```python
# On trainer initialization
if checkpoint_exists(experiment_name):
    restore_full_state()
    logger.info(f"Resuming from epoch {current_epoch}/{total_epochs}")
else:
    start_new_experiment()
```

### 2. Experiment Tracking System

**Need**: Track multiple experiments, compare results, reproduce runs

#### A. Experiment Database (SQLite)
```sql
CREATE TABLE experiments (
    id INTEGER PRIMARY KEY,
    name TEXT UNIQUE,
    model_type TEXT,
    training_scheme TEXT,
    config_json TEXT,
    status TEXT,  -- 'running', 'completed', 'failed', 'interrupted'
    start_time TIMESTAMP,
    end_time TIMESTAMP,
    current_epoch INTEGER,
    total_epochs INTEGER,
    best_val_loss REAL,
    best_val_mae REAL,
    checkpoint_path TEXT,
    git_commit TEXT,
    notes TEXT
);

CREATE TABLE experiment_metrics (
    id INTEGER PRIMARY KEY,
    experiment_id INTEGER,
    epoch INTEGER,
    train_loss REAL,
    train_mae REAL,
    val_loss REAL,
    val_mae REAL,
    learning_rate REAL,
    duration_seconds REAL,
    FOREIGN KEY(experiment_id) REFERENCES experiments(id)
);

CREATE TABLE experiment_trajectories (
    id INTEGER PRIMARY KEY,
    experiment_id INTEGER,
    trajectory_idx INTEGER,
    trajectory_rmse REAL,
    trajectory_mae REAL,
    timestep_errors TEXT,  -- JSON array of per-timestep errors
    FOREIGN KEY(experiment_id) REFERENCES experiments(id)
);
```

#### B. Experiment Manager CLI
```bash
# List experiments
python experiment_manager.py list --status running

# Resume interrupted experiment
python experiment_manager.py resume --name "LSTM_boat_run0"

# Compare experiments
python experiment_manager.py compare --experiments "LSTM_run0,LSTM_run1,LSTM_run2"

# Export results
python experiment_manager.py export --experiment "LSTM_run0" --format csv

# Clean old experiments
python experiment_manager.py clean --older-than 30d --status failed
```

### 3. RSS Experiment Runner

**Purpose**: Orchestrate multiple experiments from RSS configuration

#### A. Experiment Configuration Format
```yaml
# rss_experiments.yaml
experiment_suite:
  name: "RSS_2020_RNN_Reproduction"
  description: "Reproduce RSS-2020 paper results for RNN models"

  data:
    train_path: "data/boat/train_full_random.h5"
    val_path: "data/boat/val.h5"
    test_path: "data/boat/test.h5"
    sequence_length: 12
    forecast_horizon: 1
    trajectory_length: 20
    input_features: ["vx", "vy", "vz", "x", "y"]  # 5 features
    output_features: ["vx", "vy", "vz"]  # 3 predictions

  training:
    training_scheme: "continuous"
    max_iterations: 10000
    batch_size: 64
    val_batch_size: 10000
    test_batch_size: 10000
    learning_rate: 0.001
    dropout: 0.1
    optimizer: "adam"
    loss: "mse"
    early_stopping_patience: 50
    checkpoint_frequency: 5  # epochs

  models:
    - name: "RNN_hs32_l1"
      type: "RNN"
      hidden_units: [32]
      activation: "lrelu"
      stateful: true
    - name: "RNN_hs64_l1"
      type: "RNN"
      hidden_units: [64]
      activation: "lrelu"
      stateful: true
    - name: "LSTM_hs32_l1"
      type: "LSTM"
      hidden_units: [32]
      activation: "tanh"
      stateful: true
    # ... more models

  validation:
    runs_per_model: 3
    random_seeds: [42, 123, 456]
    metrics:
      - single_step_rmse
      - single_step_mae
      - multi_step_rmse
      - multi_step_mae
      - trajectory_evaluation  # 50 trajectories × 20 steps
```

#### B. Experiment Runner Script
```python
#!/usr/bin/env python3
"""
RSS Experiment Runner

Orchestrates multiple training runs for RSS paper reproduction.
Handles interruptions, resumption, and result aggregation.
"""

import yaml
from pathlib import Path
from experiment_manager import ExperimentManager
from trainer import Trainer
from continuous_rnn_trainer import ContinuousRNNTrainer

def run_experiment_suite(config_path: str):
    """Run full experiment suite with resumption support."""
    config = yaml.safe_load(Path(config_path).read_text())
    manager = ExperimentManager()

    for model_config in config['models']:
        for run_idx, seed in enumerate(config['validation']['random_seeds']):
            exp_name = f"{model_config['name']}_run{run_idx}"

            # Check if experiment already exists
            experiment = manager.get_experiment(exp_name)

            if experiment and experiment.status == 'completed':
                logger.info(f"Skipping completed experiment: {exp_name}")
                continue
            elif experiment and experiment.status in ['running', 'interrupted']:
                logger.info(f"Resuming interrupted experiment: {exp_name}")
                trainer = load_experiment(experiment)
            else:
                logger.info(f"Starting new experiment: {exp_name}")
                trainer = create_experiment(exp_name, model_config, config, seed)

            # Train with resumption support
            try:
                trainer.train()
                manager.mark_completed(exp_name)
            except KeyboardInterrupt:
                manager.mark_interrupted(exp_name)
                logger.info(f"Experiment {exp_name} interrupted, saved checkpoint")
                raise
            except Exception as e:
                manager.mark_failed(exp_name, str(e))
                logger.error(f"Experiment {exp_name} failed: {e}")
                continue
```

### 4. Monitoring During Long Runs

#### A. Real-time Monitoring (Already Implemented)
- ✅ Prometheus metrics
- ✅ Grafana dashboards
- ✅ TensorBoard logging

#### B. Additional Monitoring Needs
- **Email/Slack notifications** for:
  - Experiment completion
  - Early stopping triggered
  - Errors/failures
  - Best model updates
- **Progress estimates**:
  - Time remaining
  - Iterations/second
  - ETA for completion
- **Resource monitoring**:
  - GPU utilization
  - Memory usage
  - Disk space for checkpoints

### 5. Data Pipeline for RSS

#### A. Boat Data Structure
```
HDF5 File Structure:
- Key: 'train_X' (or 'val_X', 'test_X')
- Shape: [N_samples, N_features]
- Columns: [timestamp, continuity, vx, vy, vz, x, y, z, thrust, rudder]
           └─ index 0   └─ boundary  └────── 6 states ──────┘ └─ 2 commands ─┘
```

#### B. Data Loader Configuration
```python
from data_loaders import BoatDataLoader, load_boat_data

# Load boat data with RSS config
splits = load_boat_data(
    data_path='data/boat/train_full_random.h5',
    sequence_length=12,           # RSS: used_points
    forecast_horizon=1,           # RSS: pred_points
    trajectory_length=20,         # RSS: traj_length
    input_features=['vx', 'vy', 'vz', 'x', 'y'],  # 5 features
    output_features=['vx', 'vy', 'vz'],  # 3 predictions
    normalize=True,
    normalization_method='zscore'
)
```

### 6. Result Aggregation and Reporting

#### A. Per-Experiment Results
- Single-step RMSE/MAE on test set
- Multi-step RMSE/MAE (20-step trajectories)
- Per-timestep error breakdown
- Training curves (loss, metrics over epochs)
- Training time, iterations/second

#### B. Cross-Run Statistics
For each model configuration (3 runs):
- Mean ± std dev of metrics
- Best run, worst run
- Statistical significance tests
- Comparison tables

#### C. Visualization
- Training curves (all runs overlaid)
- Trajectory predictions vs ground truth
- Error heatmaps (timestep × feature)
- Model comparison bar charts

## Implementation Plan

### Phase 1: Enhanced Checkpointing (Priority 1)
1. ✅ Current: Basic checkpoint (model, optimizer, step)
2. ❌ Add: Full training state (epoch, best_loss, lr_schedule, random_state)
3. ❌ Add: Signal handlers (SIGTERM, SIGINT) for graceful shutdown
4. ❌ Add: Checkpoint metadata (timestamp, git commit, config hash)

### Phase 2: Experiment Tracking (Priority 1)
1. ❌ Create SQLite experiment database schema
2. ❌ Implement ExperimentManager class
3. ❌ Add experiment CLI (list, resume, compare, export)
4. ❌ Integrate with Trainer class

### Phase 3: RSS Experiment Runner (Priority 2)
1. ❌ Create YAML configuration format
2. ❌ Implement experiment runner script
3. ❌ Add RSS-specific configurations (model search parameters)
4. ❌ Test with small experiment suite

### Phase 4: Validation & Results (Priority 2)
1. ❌ Integrate multi-step trajectory evaluation
2. ❌ Add result aggregation across runs
3. ❌ Create visualization scripts
4. ❌ Generate comparison reports

### Phase 5: Production Run (Priority 3)
1. ❌ Run full RSS experiment suite
2. ❌ Monitor and handle interruptions
3. ❌ Aggregate results
4. ❌ Compare with original RSS-2020 paper

## Risk Mitigation

### Risk 1: Long Training Times
- **Mitigation**:
  - Start with small model search (3-5 models)
  - Use checkpoint frequency to limit loss from interruptions
  - Parallelize independent runs if multiple GPUs available

### Risk 2: Out of Memory
- **Mitigation**:
  - Validate batch sizes on small test first
  - Use gradient accumulation if needed
  - Monitor memory usage in Grafana

### Risk 3: Data Loading Bottleneck
- **Mitigation**:
  - Profile data loading (already have profiling.py)
  - Use tf.data prefetching
  - Cache normalized data if memory allows

### Risk 4: Checkpoint Storage
- **Mitigation**:
  - Estimate: 3 checkpoints × 200 experiments × 10MB = ~6GB
  - Monitor disk space
  - Implement checkpoint cleanup for completed experiments

## Additional Requirements

### 1. Quick Validation Test (~1 minute)

**Purpose**: Validate entire pipeline before long experiments

**Test Configuration**:
```yaml
# test_experiment.yaml
experiment_suite:
  name: "Quick_Validation_Test"
  description: "1-minute test to validate resumption and visualization"

  data:
    train_path: "data/boat/train_full_random.h5"
    val_path: "data/boat/val.h5"
    test_path: "data/boat/test.h5"
    sequence_length: 12
    forecast_horizon: 1
    trajectory_length: 20
    input_features: ["vx", "vy", "vz", "x", "y"]
    output_features: ["vx", "vy", "vz"]

  training:
    training_scheme: "continuous"
    max_iterations: 50  # Very short run
    batch_size: 64
    learning_rate: 0.001

  models:
    - name: "LSTM_test"
      type: "LSTM"
      hidden_units: [32]

  validation:
    runs_per_model: 1
    random_seeds: [42]
```

**Test Procedure**:
1. Start experiment
2. Let run for 30 seconds (~25 iterations)
3. Send SIGINT (Ctrl+C) to interrupt
4. Verify checkpoint saved with full state
5. Resume experiment
6. Verify training continues from correct iteration
7. Let complete (~25 more iterations)
8. Check Prometheus/Grafana metrics updated
9. Check TensorBoard logs continuous
10. Verify experiment database updated

**Success Criteria**:
- ✅ Graceful interruption (no data loss)
- ✅ Successful resume from exact state
- ✅ Metrics continuous across interruption
- ✅ Experiment status correctly tracked
- ✅ Total time < 90 seconds

### 2. Time Estimation System

**Need**: Predict total time for full RSS experiment suite

#### A. Time Estimation Components

```python
class ExperimentTimeEstimator:
    """Estimate total time for experiment suite."""

    def estimate_single_run(
        self,
        model_type: str,
        hidden_units: list,
        sequence_length: int,
        batch_size: int,
        max_iterations: int,
        data_size: int
    ) -> Dict[str, float]:
        """
        Estimate time for a single training run.

        Returns:
            {
                'iterations_per_second': float,
                'total_iterations': int,
                'estimated_seconds': float,
                'estimated_hours': float,
                'confidence': str  # 'measured' or 'estimated'
            }
        """
        # If we have historical data, use it
        historical = self._get_historical_metrics(
            model_type, hidden_units, batch_size
        )

        if historical:
            iter_per_sec = historical['avg_iterations_per_second']
            confidence = 'measured'
        else:
            # Estimate based on model complexity
            iter_per_sec = self._estimate_speed(
                model_type, hidden_units, sequence_length, batch_size
            )
            confidence = 'estimated'

        total_seconds = max_iterations / iter_per_sec

        return {
            'iterations_per_second': iter_per_sec,
            'total_iterations': max_iterations,
            'estimated_seconds': total_seconds,
            'estimated_hours': total_seconds / 3600,
            'confidence': confidence
        }

    def estimate_full_suite(self, config_path: str) -> Dict:
        """
        Estimate time for full experiment suite.

        Returns summary with total time, per-model breakdown,
        and scheduling recommendations.
        """
        config = yaml.safe_load(Path(config_path).read_text())

        estimates = []
        total_seconds = 0

        for model_config in config['models']:
            runs = config['validation']['runs_per_model']
            single_run = self.estimate_single_run(
                model_config['type'],
                model_config['hidden_units'],
                config['data']['sequence_length'],
                config['training']['batch_size'],
                config['training']['max_iterations'],
                self._get_data_size(config['data']['train_path'])
            )

            model_total = single_run['estimated_seconds'] * runs
            total_seconds += model_total

            estimates.append({
                'model': model_config['name'],
                'runs': runs,
                'per_run_hours': single_run['estimated_hours'],
                'total_hours': model_total / 3600,
                'confidence': single_run['confidence']
            })

        return {
            'total_experiments': len(config['models']) * config['validation']['runs_per_model'],
            'total_hours': total_seconds / 3600,
            'total_days': total_seconds / 86400,
            'per_model_estimates': estimates,
            'scheduling_recommendation': self._recommend_schedule(total_seconds)
        }
```

#### B. Time Estimation CLI

```bash
# Estimate time for experiment suite
python experiment_manager.py estimate --config rss_experiments.yaml

# Output:
# RSS Experiment Suite Time Estimation
# =====================================
# Total experiments: 45 (15 models × 3 runs)
# Estimated total time: 36.5 hours (1.5 days)
#
# Per-model breakdown:
#   LSTM_hs32_l1: 3 runs × 0.8 hours = 2.4 hours (measured)
#   LSTM_hs64_l1: 3 runs × 1.2 hours = 3.6 hours (measured)
#   RNN_hs32_l1:  3 runs × 0.6 hours = 1.8 hours (estimated)
#   ...
#
# Scheduling recommendation:
#   - Schedule 1: 2 nights (8pm-6am, 10 hours each)
#   - Schedule 2: 1 weekend (Saturday 8am - Sunday 8pm, 36 hours)
#   - Schedule 3: 4 nights (8pm-6am, 10 hours each, with buffer)

# Calibrate estimator with actual run
python experiment_manager.py calibrate --experiment LSTM_test_run0
```

### 3. Scheduling System

**Need**: Auto-start/stop experiments based on time windows

#### A. Schedule Configuration

```yaml
# schedule.yaml
scheduler:
  enabled: true
  mode: "time_windows"  # or "continuous"

  time_windows:
    # Run during night hours (no one working)
    - name: "night"
      days: ["monday", "tuesday", "wednesday", "thursday", "friday"]
      start_time: "20:00"  # 8 PM
      end_time: "06:00"    # 6 AM
      priority: "high"

    # Run during weekends
    - name: "weekend"
      days: ["saturday", "sunday"]
      start_time: "00:00"
      end_time: "23:59"
      priority: "high"

    # Optional: Run during work hours if low priority
    - name: "work_hours_low_priority"
      days: ["monday", "tuesday", "wednesday", "thursday", "friday"]
      start_time: "09:00"
      end_time: "17:00"
      priority: "low"
      enabled: false

  behavior:
    graceful_shutdown_time: 300  # 5 minutes warning before window end
    checkpoint_before_shutdown: true
    notify_on_start: true
    notify_on_stop: true
    resume_on_start: true
```

#### B. Scheduler Implementation

```python
class ExperimentScheduler:
    """Schedule experiments based on time windows."""

    def __init__(self, config_path: str):
        self.config = yaml.safe_load(Path(config_path).read_text())
        self.current_experiment = None
        self.shutdown_event = threading.Event()

    def is_in_time_window(self) -> bool:
        """Check if current time is within allowed windows."""
        now = datetime.now()
        current_day = now.strftime('%A').lower()
        current_time = now.time()

        for window in self.config['scheduler']['time_windows']:
            if not window.get('enabled', True):
                continue

            if current_day not in window['days']:
                continue

            start = datetime.strptime(window['start_time'], '%H:%M').time()
            end = datetime.strptime(window['end_time'], '%H:%M').time()

            # Handle overnight windows (e.g., 20:00 - 06:00)
            if start > end:
                if current_time >= start or current_time <= end:
                    return True
            else:
                if start <= current_time <= end:
                    return True

        return False

    def time_until_next_window(self) -> timedelta:
        """Calculate time until next allowed window."""
        # Implementation to find next window
        pass

    def time_until_window_end(self) -> timedelta:
        """Calculate time until current window ends."""
        # Implementation to find window end
        pass

    def run_scheduled_experiments(self, experiment_suite_config: str):
        """
        Run experiments only during scheduled time windows.
        Auto-pause and resume based on schedule.
        """
        while True:
            if self.is_in_time_window():
                # We're in allowed time window
                time_remaining = self.time_until_window_end()

                if time_remaining.total_seconds() < 600:  # Less than 10 min
                    logger.info("Less than 10 min in window, waiting for next")
                    self._wait_for_next_window()
                    continue

                logger.info(f"Starting/resuming experiments ({time_remaining} remaining)")

                try:
                    self._run_next_experiment(experiment_suite_config)
                except WindowEndingException:
                    logger.info("Time window ending, graceful shutdown")
                    self._graceful_shutdown()
                    self._wait_for_next_window()
            else:
                # Outside time window, wait
                time_until = self.time_until_next_window()
                logger.info(f"Outside time window, sleeping until {time_until}")
                self._wait_for_next_window()

    def _monitor_time_window(self, experiment_runner):
        """Background thread to monitor time window and signal shutdown."""
        shutdown_time = self.config['scheduler']['behavior']['graceful_shutdown_time']

        while not self.shutdown_event.is_set():
            time_remaining = self.time_until_window_end()

            if time_remaining.total_seconds() <= shutdown_time:
                logger.warning(f"Window ending in {time_remaining}, signaling shutdown")
                experiment_runner.signal_graceful_shutdown()
                break

            time.sleep(60)  # Check every minute
```

#### C. Scheduler CLI

```bash
# Start scheduled experiment suite
python experiment_scheduler.py start --config rss_experiments.yaml --schedule schedule.yaml

# Output:
# Experiment Scheduler Started
# =============================
# Current time: Tuesday 14:30
# Status: Outside time window
# Next window: Tuesday 20:00 (in 5h 30m)
#
# Waiting for next window...
# [Tuesday 20:00] Window 'night' started (10h 0m available)
# [Tuesday 20:01] Starting experiment: LSTM_hs32_l1_run0
# [Tuesday 20:45] Completed: LSTM_hs32_l1_run0 (0.75h)
# [Tuesday 20:46] Starting experiment: LSTM_hs32_l1_run1
# ...
# [Wednesday 05:55] Window ending in 5 minutes, checkpointing...
# [Wednesday 05:56] Graceful shutdown complete
# [Wednesday 05:56] Next window: Wednesday 20:00 (in 14h 4m)

# Check scheduler status
python experiment_scheduler.py status

# Stop scheduler
python experiment_scheduler.py stop
```

### 4. Power Consumption Tracking

**Need**: Track GPU/CPU usage for power estimation

#### A. Power Metrics in Prometheus

```python
from prometheus_client import Gauge

class PowerMetrics:
    """Track power consumption metrics."""

    def __init__(self, port: int = 8002):
        # GPU metrics
        self.gpu_power_watts = Gauge(
            'gpu_power_watts',
            'Current GPU power consumption in watts',
            ['gpu_id']
        )
        self.gpu_utilization_percent = Gauge(
            'gpu_utilization_percent',
            'GPU utilization percentage',
            ['gpu_id']
        )
        self.gpu_memory_used_mb = Gauge(
            'gpu_memory_used_mb',
            'GPU memory used in MB',
            ['gpu_id']
        )
        self.gpu_temperature_celsius = Gauge(
            'gpu_temperature_celsius',
            'GPU temperature in Celsius',
            ['gpu_id']
        )

        # CPU metrics
        self.cpu_utilization_percent = Gauge(
            'cpu_utilization_percent',
            'CPU utilization percentage per core',
            ['core_id']
        )
        self.cpu_power_watts = Gauge(
            'cpu_power_watts',
            'Estimated CPU power consumption in watts'
        )

        # Aggregate metrics
        self.total_power_watts = Gauge(
            'total_power_watts',
            'Total system power consumption estimate'
        )
        self.cumulative_energy_kwh = Gauge(
            'cumulative_energy_kwh',
            'Cumulative energy used since start (kWh)'
        )

        # Start monitoring
        self._start_monitoring()

    def _start_monitoring(self):
        """Start background thread to collect metrics."""
        def monitor():
            start_time = time.time()
            cumulative_joules = 0

            while True:
                # Collect GPU metrics using nvidia-smi
                gpu_metrics = self._get_gpu_metrics()
                for gpu_id, metrics in gpu_metrics.items():
                    self.gpu_power_watts.labels(gpu_id=gpu_id).set(metrics['power_watts'])
                    self.gpu_utilization_percent.labels(gpu_id=gpu_id).set(metrics['utilization'])
                    self.gpu_memory_used_mb.labels(gpu_id=gpu_id).set(metrics['memory_mb'])
                    self.gpu_temperature_celsius.labels(gpu_id=gpu_id).set(metrics['temperature'])

                # Collect CPU metrics
                cpu_metrics = self._get_cpu_metrics()
                for core_id, util in enumerate(cpu_metrics['per_core_utilization']):
                    self.cpu_utilization_percent.labels(core_id=core_id).set(util)
                self.cpu_power_watts.set(cpu_metrics['power_watts'])

                # Calculate total power
                total_gpu_power = sum(m['power_watts'] for m in gpu_metrics.values())
                total_power = total_gpu_power + cpu_metrics['power_watts']
                self.total_power_watts.set(total_power)

                # Update cumulative energy (power × time)
                elapsed = time.time() - start_time
                cumulative_joules += total_power  # Approximate (watts × 1 second)
                cumulative_kwh = (cumulative_joules / 3600) / 1000
                self.cumulative_energy_kwh.set(cumulative_kwh)

                time.sleep(1)  # Update every second

        thread = threading.Thread(target=monitor, daemon=True)
        thread.start()

    def _get_gpu_metrics(self) -> Dict[str, Dict]:
        """Get GPU metrics using nvidia-smi."""
        try:
            result = subprocess.run(
                [
                    'nvidia-smi',
                    '--query-gpu=index,power.draw,utilization.gpu,memory.used,temperature.gpu',
                    '--format=csv,noheader,nounits'
                ],
                capture_output=True,
                text=True
            )

            metrics = {}
            for line in result.stdout.strip().split('\n'):
                if not line:
                    continue
                idx, power, util, mem, temp = line.split(',')
                metrics[idx.strip()] = {
                    'power_watts': float(power.strip()),
                    'utilization': float(util.strip()),
                    'memory_mb': float(mem.strip()),
                    'temperature': float(temp.strip())
                }

            return metrics
        except Exception as e:
            logger.warning(f"Failed to get GPU metrics: {e}")
            return {}

    def _get_cpu_metrics(self) -> Dict:
        """Get CPU metrics using psutil."""
        import psutil

        # Per-core utilization
        per_core = psutil.cpu_percent(interval=1, percpu=True)

        # Estimate CPU power (very rough)
        # Typical CPU TDP: 65W-150W, scale by utilization
        avg_util = sum(per_core) / len(per_core)
        estimated_tdp = 95  # Watts (typical value)
        estimated_power = (avg_util / 100) * estimated_tdp

        return {
            'per_core_utilization': per_core,
            'power_watts': estimated_power
        }
```

#### B. Power Dashboard

Add to Grafana dashboard:
- Real-time power consumption (GPU + CPU)
- Cumulative energy usage (kWh)
- Energy cost estimate (kWh × electricity rate)
- GPU/CPU utilization over time
- Temperature monitoring
- Power efficiency (samples/joule)

#### C. Power Report

```bash
# Get power report for experiment
python experiment_manager.py power-report --experiment LSTM_run0

# Output:
# Power Consumption Report: LSTM_run0
# ===================================
# Duration: 2.3 hours
#
# GPU Metrics:
#   Average power: 180 W
#   Peak power: 245 W
#   Total energy: 0.414 kWh
#   Utilization: 87%
#   Temperature: avg 68°C, max 75°C
#
# CPU Metrics:
#   Average power: 45 W
#   Total energy: 0.104 kWh
#   Utilization: 35%
#
# Total Energy: 0.518 kWh
# Estimated cost: $0.078 (at $0.15/kWh)
#
# Efficiency: 2,450 samples/joule
```

## Success Criteria

1. **Resumption**: Experiment can be stopped and resumed without data loss
2. **Reproducibility**: Same config + seed → same results
3. **Tracking**: All experiments logged and queryable
4. **Completeness**: All RSS model configurations tested with 3 runs each
5. **Comparison**: Results comparable to original RSS-2020 paper
6. **Validation**: 1-minute test successfully validates entire pipeline
7. **Estimation**: Accurate time estimates for full experiment suite
8. **Scheduling**: Automated start/stop based on time windows
9. **Monitoring**: Power consumption tracked throughout experiments

## Implementation Phases (Updated)

### Phase 1: Enhanced Checkpointing & Signal Handling (Priority 1)
**Duration**: ~4 hours

1. ✅ Current: Basic checkpoint (model, optimizer, step)
2. ❌ Add full training state to checkpoint:
   - Current epoch number
   - Best validation loss
   - Epochs without improvement
   - Learning rate schedule state
   - Random seed state (NumPy, TensorFlow)
3. ❌ Add signal handlers (SIGTERM, SIGINT) for graceful shutdown
4. ❌ Add checkpoint metadata (timestamp, git commit, config hash)
5. ❌ Test checkpoint save/restore with state validation

### Phase 2: Power Consumption Monitoring (Priority 1)
**Duration**: ~3 hours

1. ❌ Create PowerMetrics class with Prometheus integration
2. ❌ Implement GPU metrics collection (nvidia-smi)
3. ❌ Implement CPU metrics collection (psutil)
4. ❌ Add cumulative energy tracking (kWh)
5. ❌ Update Grafana dashboard with power panels
6. ❌ Test power monitoring during training

### Phase 3: Experiment Tracking Database (Priority 1)
**Duration**: ~6 hours

1. ❌ Design SQLite schema (experiments, metrics, trajectories)
2. ❌ Implement ExperimentManager class
3. ❌ Add CRUD operations (create, read, update, delete)
4. ❌ Integrate with Trainer class
5. ❌ Add experiment status tracking (running, completed, failed, interrupted)
6. ❌ Test database operations

### Phase 4: Quick Validation Test (Priority 1)
**Duration**: ~2 hours

1. ❌ Create test_experiment.yaml (50 iterations, 1 model)
2. ❌ Create test runner script
3. ❌ Test full pipeline:
   - Start → interrupt → checkpoint → resume → complete
   - Verify Prometheus metrics
   - Verify TensorBoard logs
   - Verify experiment database
4. ❌ Document test procedure
5. ❌ Validate success criteria (<90 seconds total)

**CRITICAL**: Must pass before proceeding to Phase 5

### Phase 5: Time Estimation System (Priority 2)
**Duration**: ~4 hours

1. ❌ Implement ExperimentTimeEstimator class
2. ❌ Add historical metrics storage
3. ❌ Add speed estimation algorithms
4. ❌ Implement CLI for estimation
5. ❌ Add scheduling recommendations
6. ❌ Test with quick validation experiment
7. ❌ Calibrate with actual runs

### Phase 6: Scheduling System (Priority 2)
**Duration**: ~6 hours

1. ❌ Design schedule.yaml format
2. ❌ Implement ExperimentScheduler class
3. ❌ Add time window checking logic
4. ❌ Add graceful shutdown for window end
5. ❌ Implement scheduler CLI
6. ❌ Add notifications (optional: email/Slack)
7. ❌ Test with mock time windows

### Phase 7: Experiment CLI & Management (Priority 2)
**Duration**: ~4 hours

1. ❌ Create experiment_manager.py CLI
2. ❌ Implement commands:
   - list (filter by status, date, model)
   - resume (restart interrupted experiment)
   - compare (side-by-side metrics)
   - export (CSV, JSON)
   - power-report (energy consumption)
   - clean (remove old experiments)
3. ❌ Add formatted output (tables, colors)
4. ❌ Test all CLI commands

### Phase 8: RSS Experiment Configuration (Priority 2)
**Duration**: ~3 hours

1. ❌ Create YAML configuration format
2. ❌ Create rss_experiments.yaml with full model list
3. ❌ Implement experiment runner script
4. ❌ Add experiment suite validation
5. ❌ Test with subset of models

### Phase 9: Test Run with Scheduling (Priority 3)
**Duration**: ~2 nights (automated)

1. ❌ Create small RSS subset (3 models × 3 runs = 9 experiments)
2. ❌ Configure night-time schedule (e.g., 8pm-6am)
3. ❌ Start scheduled experiment suite
4. ❌ Monitor first night run
5. ❌ Verify resume on second night
6. ❌ Validate all metrics collected
7. ❌ Generate power consumption report

### Phase 10: Full RSS Production Run (Priority 3)
**Duration**: ~1-2 weeks (automated, scheduled)

1. ❌ Finalize full RSS model list
2. ❌ Run time estimation
3. ❌ Configure production schedule
4. ❌ Start full experiment suite
5. ❌ Monitor progress daily
6. ❌ Handle any interruptions
7. ❌ Aggregate results
8. ❌ Generate comparison with RSS-2020 paper

## Estimated Total Implementation Time

- **Phase 1-4** (Critical Path): ~15 hours of development + 2 hours testing
- **Phase 5-7** (Features): ~14 hours of development
- **Phase 8** (Configuration): ~3 hours
- **Phase 9** (Test Run): ~2 nights automated
- **Phase 10** (Production): ~1-2 weeks automated

**Total Development**: ~32 hours (4 work days)
**Total Experiment Time**: ~2-3 weeks (mostly automated, scheduled)

## Next Steps (Prioritized)

1. ✅ Review and approve this updated plan
2. ❌ Implement Phase 1: Enhanced Checkpointing (4h)
3. ❌ Implement Phase 2: Power Monitoring (3h)
4. ❌ Implement Phase 3: Experiment Tracking (6h)
5. ❌ Implement Phase 4: Quick Validation Test (2h)
6. ❌ **GATE**: Validate 1-minute test passes all criteria
7. ❌ Implement Phase 5-8: Time estimation, scheduling, CLI, RSS config (17h)
8. ❌ **GATE**: Test with small scheduled experiment (2 nights)
9. ❌ Launch Phase 10: Full RSS production run (1-2 weeks)

**Decision Point**: After Phase 4 validation test, decide whether to proceed with scheduling system (Phases 5-6) or run experiments manually with careful monitoring.
