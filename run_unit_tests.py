#!/usr/bin/env python3
"""
Run all unit tests and provide a clear summary.

Unit tests are tests that don't require external dependencies like databases or GPUs.
This script runs only the unit test files and provides a comprehensive summary.
"""

import sys
import subprocess
import time
from pathlib import Path
from typing import Tuple, Dict


# ANSI color codes for terminal output
class Colors:
    GREEN = "\033[92m"
    RED = "\033[91m"
    YELLOW = "\033[93m"
    BLUE = "\033[94m"
    BOLD = "\033[1m"
    RESET = "\033[0m"


# List of unit test files
# These tests run in the Docker environment with PostgreSQL and GPU available.
# Tests are organized by category for clarity.
#
# Excluded tests:
# - test_data_leakage.py: Requires specific experiment result files
# - test_stratified_kfold.py: Requires specific experiment result files (redundant with test_stratified_kfold_integration.py)
# - test_pipeline_integration.py: Long-running end-to-end test
UNIT_TEST_FILES = [
    # Core functionality
    "tests/test_config_unit.py",
    "tests/test_models_unit.py",
    "tests/test_model_defaults.py",  # BUG-007 non-regression tests
    "tests/test_trainer_unit.py",
    "tests/test_utils.py",
    "tests/test_model_registry.py",
    # Training schemes
    "tests/test_per.py",
    "tests/test_per_trainer.py",
    "tests/test_grad_trainer.py",
    "tests/test_grad_weighted_metrics.py",
    "tests/test_experiment_runner.py",
    # Model behavior
    "tests/test_stateful_rnn.py",
    "tests/test_continuous_rnn_trainer.py",
    "tests/test_multistep_evaluation.py",
    "tests/test_multistep_prediction.py",
    "tests/test_attention_pooling.py",
    "tests/test_convergence.py",
    "tests/test_multivariate.py",
    "tests/test_dynamics_data.py",
    # Data handling
    "tests/test_data_loaders.py",
    "tests/test_data_sources.py",
    "tests/test_kfold.py",
    "tests/test_stratified_kfold_integration.py",
    "tests/test_database_integration.py",
    # Distributional forecasting
    "tests/test_distributional/test_quantile.py",
    "tests/test_distributional_e2e.py",
    "tests/test_calibration_improvements.py",
    # Inference and serving
    "tests/test_inference_engine.py",
    "tests/test_inference_server.py",
    # Infrastructure
    "tests/test_visualization.py",
    "tests/test_enhanced_checkpointing.py",
    "tests/test_power_monitoring.py",
    # GPU tests (gracefully skips if no GPU available)
    "tests/test_models_gpu.py",
]


def print_header(text: str):
    """Print a formatted header."""
    print(f"\n{Colors.BOLD}{Colors.BLUE}{'=' * 80}{Colors.RESET}")
    print(f"{Colors.BOLD}{Colors.BLUE}{text.center(80)}{Colors.RESET}")
    print(f"{Colors.BOLD}{Colors.BLUE}{'=' * 80}{Colors.RESET}\n")


def print_separator():
    """Print a separator line."""
    print(f"{Colors.BLUE}{'-' * 80}{Colors.RESET}")


def run_test_file(test_file: str) -> Tuple[bool, str, float, Dict]:
    """
    Run a single test file and return results.

    Returns:
        Tuple of (success, output, duration, stats)
        stats is dict with keys: tests_run, failures, errors, skipped
    """
    print(f"\n{Colors.BOLD}Running: {test_file}{Colors.RESET}")

    start_time = time.time()
    result = subprocess.run(
        [sys.executable, test_file, "-v"],
        capture_output=True,
        text=True,
        cwd=Path(__file__).parent,
    )
    duration = time.time() - start_time

    # Parse output for statistics
    output = result.stdout + result.stderr
    stats = parse_test_output(output)

    success = result.returncode == 0

    # Print immediate feedback
    if success:
        print(
            f"{Colors.GREEN}✓ PASSED{Colors.RESET} ({duration:.2f}s) - {stats['tests_run']} tests"
        )
    else:
        print(f"{Colors.RED}✗ FAILED{Colors.RESET} ({duration:.2f}s)")
        print(f"  Failures: {stats['failures']}, Errors: {stats['errors']}")

    return success, output, duration, stats


def parse_test_output(output: str) -> Dict:
    """Parse unittest output to extract statistics."""
    stats = {"tests_run": 0, "failures": 0, "errors": 0, "skipped": 0}

    # Look for the summary line like "Ran 37 tests in 2.345s"
    for line in output.split("\n"):
        if line.startswith("Ran "):
            try:
                stats["tests_run"] = int(line.split()[1])
            except (IndexError, ValueError):
                pass
        elif "FAILED" in line:
            # Parse "FAILED (failures=2, errors=1)"
            parts = line.split("(")
            if len(parts) > 1:
                details = parts[1].rstrip(")")
                for item in details.split(","):
                    item = item.strip()
                    if "=" in item:
                        key, value = item.split("=")
                        key = key.strip()
                        if key in stats:
                            try:
                                stats[key] = int(value)
                            except ValueError:
                                pass

    return stats


def main():
    """Run all unit tests and display summary."""
    print_header("FORCAST UNIT TEST RUNNER")

    print(f"{Colors.BOLD}Test files to run:{Colors.RESET}")
    for test_file in UNIT_TEST_FILES:
        exists = Path(test_file).exists()
        status = (
            f"{Colors.GREEN}✓{Colors.RESET}"
            if exists
            else f"{Colors.RED}✗{Colors.RESET}"
        )
        print(f"  {status} {test_file}")

    # Filter to only existing files
    existing_files = [f for f in UNIT_TEST_FILES if Path(f).exists()]

    if len(existing_files) < len(UNIT_TEST_FILES):
        print(
            f"\n{Colors.YELLOW}Warning: {len(UNIT_TEST_FILES) - len(existing_files)} test file(s) not found{Colors.RESET}"
        )

    if not existing_files:
        print(f"\n{Colors.RED}Error: No test files found!{Colors.RESET}")
        return 1

    print_separator()

    # Run all tests
    results = []
    total_start = time.time()

    for test_file in existing_files:
        success, output, duration, stats = run_test_file(test_file)
        results.append(
            {
                "file": test_file,
                "success": success,
                "output": output,
                "duration": duration,
                "stats": stats,
            }
        )

    total_duration = time.time() - total_start

    # Print summary
    print_header("TEST SUMMARY")

    # Overall statistics
    total_tests = sum(r["stats"]["tests_run"] for r in results)
    total_failures = sum(r["stats"]["failures"] for r in results)
    total_errors = sum(r["stats"]["errors"] for r in results)
    total_skipped = sum(r["stats"]["skipped"] for r in results)
    passed_files = sum(1 for r in results if r["success"])
    failed_files = len(results) - passed_files

    print(f"{Colors.BOLD}Overall Results:{Colors.RESET}")
    print(f"  Test Files:  {passed_files}/{len(results)} passed")
    print(
        f"  Total Tests: {total_tests} run, {total_tests - total_failures - total_errors} passed"
    )
    if total_failures > 0:
        print(f"  Failures:    {Colors.RED}{total_failures}{Colors.RESET}")
    if total_errors > 0:
        print(f"  Errors:      {Colors.RED}{total_errors}{Colors.RESET}")
    if total_skipped > 0:
        print(f"  Skipped:     {Colors.YELLOW}{total_skipped}{Colors.RESET}")
    print(f"  Duration:    {total_duration:.2f}s")

    print_separator()

    # Per-file breakdown
    print(f"\n{Colors.BOLD}Per-File Results:{Colors.RESET}\n")
    for result in results:
        status = (
            f"{Colors.GREEN}PASS{Colors.RESET}"
            if result["success"]
            else f"{Colors.RED}FAIL{Colors.RESET}"
        )
        print(
            f"  {status}  {result['file']:<40} {result['stats']['tests_run']:>3} tests  {result['duration']:>6.2f}s"
        )

    # Show failed test details
    failed_results = [r for r in results if not r["success"]]
    if failed_results:
        print_header("FAILURE DETAILS")
        for result in failed_results:
            print(f"\n{Colors.RED}{Colors.BOLD}Failed: {result['file']}{Colors.RESET}")
            print_separator()
            # Extract and print relevant error information
            output_lines = result["output"].split("\n")
            in_error_section = False
            for line in output_lines:
                if line.startswith("FAIL:") or line.startswith("ERROR:"):
                    in_error_section = True
                    print(f"{Colors.RED}{line}{Colors.RESET}")
                elif in_error_section:
                    if line.startswith("---") or line.startswith("==="):
                        in_error_section = False
                    print(line)
            print()

    # Final status
    print_separator()
    if failed_files == 0:
        print(f"\n{Colors.GREEN}{Colors.BOLD}✓ ALL UNIT TESTS PASSED!{Colors.RESET}\n")
        return 0
    else:
        print(
            f"\n{Colors.RED}{Colors.BOLD}✗ {failed_files} TEST FILE(S) FAILED{Colors.RESET}\n"
        )
        return 1


if __name__ == "__main__":
    sys.exit(main())
