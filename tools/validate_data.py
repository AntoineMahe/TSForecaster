#!/usr/bin/env python3
"""
Data Validation Utility for TSForecaster

Validates that your data files meet the requirements for TSForecaster training.

Usage:
    # CSV data
    python tools/validate_data.py --source-type csv --data-dir ./data/csv --product
    mydata

    # HDF5 data
    python tools/validate_data.py --source-type hdf5 --data-dir ./data/hdf5 --product
    mydata

    # Synthetic data (no validation needed)
    python tools/validate_data.py --source-type synthetic --product easy
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))


class DataValidator:
    """Validates time-series data for TSForecaster"""

    def __init__(self, verbose: bool = True):
        self.verbose = verbose
        self.errors = []
        self.warnings = []
        self.info = []

    def log(self, message: str, level: str = "info"):
        """Log validation message"""
        if level == "error":
            self.errors.append(message)
            if self.verbose:
                print(f"❌ ERROR: {message}")
        elif level == "warning":
            self.warnings.append(message)
            if self.verbose:
                print(f"⚠️  WARNING: {message}")
        else:
            self.info.append(message)
            if self.verbose:
                print(f"✓ {message}")

    def validate_csv(self, file_path: Path) -> tuple[bool, pd.DataFrame]:
        """Validate CSV file format"""
        # Check file exists
        if not file_path.exists():
            self.log(f"File not found: {file_path}", "error")
            return False, None

        self.log(f"File exists: {file_path}")

        # Try to read CSV
        try:
            df = pd.read_csv(file_path)
            self.log(
                f"CSV loaded successfully: {len(df)} rows, {len(df.columns)} columns"
            )
        except Exception as e:
            self.log(f"Failed to read CSV: {e}", "error")
            return False, None

        # Check minimum rows
        if len(df) < 100:
            self.log(
                f"Very small dataset: {len(df)} rows (recommended: 1000+)", "warning"
            )
        elif len(df) < 1000:
            self.log(
                f"Small dataset: {len(df)} rows (recommended: 10000+ for deep "
                "learning)",
                "warning",
            )
        else:
            self.log(f"Dataset size: {len(df)} rows")

        # Check for time column
        time_columns = ["time", "timestamp", "date", "datetime", "Time", "Timestamp"]
        time_col = None
        for col in time_columns:
            if col in df.columns:
                time_col = col
                break

        if time_col is None:
            self.log(
                "No time column found. Expected one of: time, timestamp, date, "
                "datetime",
                "error",
            )
            self.log(f"Available columns: {list(df.columns)}", "error")
            return False, None

        self.log(f"Time column found: '{time_col}'")

        # Parse time column
        try:
            df[time_col] = pd.to_datetime(df[time_col])
            self.log("Time column parsed successfully")
        except Exception as e:
            self.log(f"Failed to parse time column: {e}", "error")
            return False, None

        # Set time as index
        df.set_index(time_col, inplace=True)

        # Check chronological order
        if not df.index.is_monotonic_increasing:
            self.log("Data is NOT in chronological order", "error")
            self.log(
                "Please sort your data by time: df.sort_values('time').to_csv(...)",
                "error",
            )
            return False, None

        self.log("Chronological order: OK")

        # Check for duplicate timestamps
        duplicates = df.index.duplicated().sum()
        if duplicates > 0:
            self.log(f"Found {duplicates} duplicate timestamps", "warning")
            self.log(
                "Consider removing duplicates: df[~df.index.duplicated()]", "warning"
            )

        # Get feature columns (all except time)
        feature_cols = [col for col in df.columns if col != time_col]

        if len(feature_cols) == 0:
            self.log("No feature columns found", "error")
            return False, None

        self.log(f"Feature columns: {feature_cols}")

        # Check data types
        non_numeric_cols = []
        for col in feature_cols:
            if not pd.api.types.is_numeric_dtype(df[col]):
                non_numeric_cols.append(col)

        if non_numeric_cols:
            self.log(f"Non-numeric columns found: {non_numeric_cols}", "error")
            self.log("All feature columns must be numeric", "error")
            return False, None

        self.log("Data types: All numeric ✓")

        # Check for missing values
        missing = df[feature_cols].isnull().sum()
        total_missing = missing.sum()

        if total_missing > 0:
            self.log(f"Missing values found: {total_missing} total", "warning")
            for col in feature_cols:
                if missing[col] > 0:
                    pct = 100 * missing[col] / len(df)
                    self.log(f"  - {col}: {missing[col]} ({pct:.2f}%)", "warning")
            self.log("Consider filling missing values before training", "warning")
        else:
            self.log("Missing values: None ✓")

        # Check for infinite values
        inf_values = np.isinf(df[feature_cols].values).sum()
        if inf_values > 0:
            self.log(f"Infinite values found: {inf_values}", "error")
            return False, None

        # Check time intervals
        time_diffs = df.index.to_series().diff()
        median_interval = time_diffs.median()
        unique_intervals = time_diffs.value_counts()

        if len(unique_intervals) == 1:
            self.log(f"Time interval: {median_interval} (perfectly consistent) ✓")
        elif len(unique_intervals) <= 3:
            self.log(f"Time interval: {median_interval} (mostly consistent)")
            self.log(f"Found {len(unique_intervals)} different intervals", "warning")
        else:
            self.log("Irregular time intervals detected", "warning")
            self.log(f"Median interval: {median_interval}", "warning")
            self.log(f"Found {len(unique_intervals)} different intervals", "warning")
            self.log("Consider resampling to regular intervals", "warning")

        # Data statistics
        self.log(
            f"\nData shape: ({len(df)}, {len(feature_cols)}) - {len(df)} samples, "
            f"{len(feature_cols)} features"
        )
        self.log(f"Time range: {df.index.min()} to {df.index.max()}")
        self.log(f"Duration: {df.index.max() - df.index.min()}")

        # Feature statistics
        self.log("\nFeature statistics:")
        for col in feature_cols:
            stats = df[col].describe()
            self.log(
                f"  {col}: min={stats['min']:.4f}, max={stats['max']:.4f}, "
                f"mean={stats['mean']:.4f}, std={stats['std']:.4f}"
            )

            # Check for constant features
            if stats["std"] < 1e-10:
                self.log(
                    f"    WARNING: {col} has near-zero variance (constant?)", "warning"
                )

        return True, df

    def validate_hdf5(self, file_path: Path) -> bool:
        """Validate HDF5 file format"""
        import h5py

        # Check file exists
        if not file_path.exists():
            self.log(f"File not found: {file_path}", "error")
            return False

        self.log(f"File exists: {file_path}")

        # Try to open HDF5
        try:
            with h5py.File(file_path, "r") as f:
                # Check for data dataset
                if "data" not in f:
                    self.log("HDF5 file missing 'data' dataset", "error")
                    self.log(f"Available datasets: {list(f.keys())}", "error")
                    return False

                data = f["data"][:]
                self.log(f"Data shape: {data.shape}")

                if len(data.shape) != 2:
                    self.log(
                        f"Data must be 2D (samples, features), got shape {data.shape}",
                        "error",
                    )
                    return False

                n_samples, n_features = data.shape

                if n_samples < 100:
                    self.log(
                        f"Very small dataset: {n_samples} samples (recommended: 1000+)",
                        "warning",
                    )

                self.log(f"Dataset: {n_samples} samples, {n_features} features")

                # Check for timestamps
                if "timestamps" in f:
                    timestamps = f["timestamps"][:]
                    self.log(f"Timestamps found: {len(timestamps)} entries")
                    if len(timestamps) != n_samples:
                        self.log(
                            "Timestamp count mismatch with data samples", "warning"
                        )
                else:
                    self.log(
                        "No timestamps dataset (will be auto-generated)", "warning"
                    )

                # Check for feature names
                if "feature_names" in f.attrs:
                    feature_names = f.attrs["feature_names"]
                    self.log(f"Feature names: {feature_names}")
                else:
                    self.log(
                        "No feature names (will use generic names: feature_0, "
                        "feature_1, ...)",
                        "warning",
                    )

                # Check for missing/infinite values
                if np.isnan(data).any():
                    nan_count = np.isnan(data).sum()
                    self.log(f"Found {nan_count} NaN values", "warning")

                if np.isinf(data).any():
                    inf_count = np.isinf(data).sum()
                    self.log(f"Found {inf_count} infinite values", "error")
                    return False

                # Data statistics
                self.log("\nData statistics:")
                self.log(f"  Min: {data.min():.4f}")
                self.log(f"  Max: {data.max():.4f}")
                self.log(f"  Mean: {data.mean():.4f}")
                self.log(f"  Std: {data.std():.4f}")

        except Exception as e:
            self.log(f"Failed to read HDF5 file: {e}", "error")
            return False

        return True

    def print_summary(self) -> bool:
        """Print validation summary and return success status"""
        print("\n" + "=" * 60)
        print("VALIDATION SUMMARY")
        print("=" * 60)

        if self.errors:
            print(f"\n❌ ERRORS ({len(self.errors)}):")
            for error in self.errors:
                print(f"   - {error}")

        if self.warnings:
            print(f"\n⚠️  WARNINGS ({len(self.warnings)}):")
            for warning in self.warnings:
                print(f"   - {warning}")

        if not self.errors:
            print("\n✓ PASSED - Data is ready for training!")
            print("\nNext steps:")
            print("  1. Train a model using this data")
            print("  2. Start with a simple model (MLP, LSTM) to verify the pipeline")
            print("  3. Experiment with advanced models and training schemes")
            print("\nExample command:")
            print("  docker exec tsforecaster_training python train.py \\")
            print("    --source-type <your-source-type> \\")
            print("    --data-dir <your-data-dir> \\")
            print("    --product <your-product> \\")
            print("    --model LSTM --epochs 50")
            return True
        else:
            print("\n❌ FAILED - Please fix errors before training")
            return False


def main():
    parser = argparse.ArgumentParser(
        description="Validate data files for TSForecaster",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Validate CSV data
  python tools/validate_data.py --source-type csv --data-dir ./data/csv --product \
bitcoin

  # Validate HDF5 data
  python tools/validate_data.py --source-type hdf5 --data-dir ./data/hdf5 --product \
mydata

  # Validate data inside Docker container
  docker exec tsforecaster_training python tools/validate_data.py \\
    --source-type csv --data-dir /app/data/csv --product mydata
""",
    )

    parser.add_argument(
        "--source-type",
        type=str,
        required=True,
        choices=["csv", "hdf5", "synthetic"],
        help="Data source type",
    )

    parser.add_argument(
        "--data-dir", type=str, help="Data directory path (required for csv and hdf5)"
    )

    parser.add_argument(
        "--product",
        type=str,
        required=True,
        help="Product/dataset name (filename without extension)",
    )

    parser.add_argument("--quiet", action="store_true", help="Suppress verbose output")

    args = parser.parse_args()

    # Validation
    if args.source_type in ["csv", "hdf5"] and not args.data_dir:
        parser.error(f"--data-dir is required for source-type '{args.source_type}'")

    validator = DataValidator(verbose=not args.quiet)

    print("=" * 60)
    print("TSForecaster Data Validation")
    print("=" * 60)
    print(f"\nSource Type: {args.source_type}")
    if args.data_dir:
        print(f"Data Directory: {args.data_dir}")
    print(f"Product: {args.product}")
    print()

    success = False

    if args.source_type == "csv":
        file_path = Path(args.data_dir) / f"{args.product}.csv"
        success, df = validator.validate_csv(file_path)

    elif args.source_type == "hdf5":
        file_path = Path(args.data_dir) / f"{args.product}.h5"
        success = validator.validate_hdf5(file_path)

    elif args.source_type == "synthetic":
        print(
            "Synthetic data requires no validation - data is generated automatically."
        )
        print(f"Will generate synthetic data for difficulty level: {args.product}")
        print("\nValid difficulty levels: easy, medium, hard")
        success = True

    # Print summary
    result = validator.print_summary()

    # Exit with appropriate code
    sys.exit(0 if (success and result) else 1)


if __name__ == "__main__":
    main()
