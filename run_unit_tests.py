#!/usr/bin/env python3
"""
Run all unit tests and provide a clear summary.

Unit tests are tests that don't require external dependencies like databases or GPUs.
This script runs only the unit test files and provides a comprehensive summary.
"""

import contextlib
import subprocess
import sys
import time
from pathlib import Path


def _load_script_only_files() -> set[str]:
    """Read ``collect_ignore`` from ``tests/conftest.py``.

    pytest's ``collect_ignore`` is only honored during directory traversal,
    so when we invoke pytest with an explicit file path it still tries to
    collect — and explodes if the file uses fixture-shaped argument names
    that aren't real fixtures (e.g. test_distributional_e2e.py). The runner
    pre-filters those files and runs them as scripts directly.
    """
    conftest_path = Path(__file__).parent / "tests" / "conftest.py"
    if not conftest_path.exists():
        return set()
    namespace: dict[str, object] = {}
    exec(conftest_path.read_text(), namespace)  # noqa: S102 — local trusted file
    return {f"tests/{name}" for name in namespace.get("collect_ignore", []) or []}


_SCRIPT_ONLY_FILES = _load_script_only_files()


# ANSI color codes for terminal output
class Colors:
    GREEN = "\033[92m"
    RED = "\033[91m"
    YELLOW = "\033[93m"
    BLUE = "\033[94m"
    BOLD = "\033[1m"
    RESET = "\033[0m"


# List of unit test files invoked by this runner.
#
# The runner now drives pytest under the hood (one subprocess per file), so
# every test the file actually contains gets executed — including ones that
# would never be reached via the file's ``__main__`` block.
#
# Files excluded from this list are also excluded from ``pytest tests/`` via
# ``tests/conftest.py``'s ``collect_ignore`` (single source of truth):
# - test_data_leakage.py: Requires specific experiment result files
# - test_stratified_kfold.py: Requires specific experiment result files
#   (redundant with test_stratified_kfold_integration.py)
# - test_pipeline_integration.py: Long-running end-to-end test
# - test_distributional_e2e.py: Runnable validation script, not pytest module.
#   Still listed below — the runner falls back to direct script execution
#   when pytest reports "no tests collected" (exit code 5).
UNIT_TEST_FILES = [
    # Core functionality
    "tests/test_config_unit.py",
    "tests/test_models_unit.py",
    "tests/test_attention_multistep_head.py",  # causal multi-step head regression
    "tests/test_model_defaults.py",  # BUG-007 non-regression tests
    "tests/test_trainer_unit.py",
    "tests/test_trainer_optimizer.py",  # clipnorm, LR schedule, reduce-LR guard
    "tests/test_lr_schedules.py",  # WarmupCosineDecay values and validation
    "tests/test_decoder_norm_first.py",  # pre-LN option of TransformerDecoder
    "tests/test_trainer_loop_smoke.py",  # train_step/val_step P1 smoke (point + dist)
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
    "tests/test_jint_data_loader.py",  # timestamp column regression
    # Data handling
    "tests/test_data_loaders.py",
    "tests/test_data_sources.py",
    "tests/test_kfold.py",
    "tests/test_stratified_kfold_integration.py",
    "tests/test_database_integration.py",
    "tests/test_multi_granularity_causality.py",  # MGP-B1 regression
    "tests/test_multi_granularity_pipeline.py",  # pipeline smoke + M7 regression
    # Distributional forecasting
    "tests/test_distributional/test_quantile.py",
    "tests/test_distributional/test_multistep.py",  # DIST-1, DIST-3 regressions
    "tests/test_distributional/test_wrappers.py",  # factory + forecaster smoke
    "tests/test_distributional_e2e.py",
    "tests/test_calibration_improvements.py",
    # Inference and serving
    "tests/test_inference_engine.py",
    "tests/test_inference_server.py",
    "tests/test_batch_inference.py",
    # Infrastructure
    "tests/test_config_save.py",
    "tests/test_visualization.py",
    "tests/test_enhanced_checkpointing.py",
    "tests/test_trainer_resume_guard.py",  # opt-in resume
    "tests/test_jint_reproduce_folds.py",  # per-fold checkpoint dirs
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


def print_failure_extract(output: str, max_lines: int = 80) -> None:
    """Print the most useful slice of a failed run's output.

    For pytest output: prints the FAILURES section (between ``=== FAILURES ===``
    and ``=== short test summary info ===``) plus the short summary itself.
    For unittest output: prints any FAIL/ERROR sections.
    Falls back to the last ``max_lines`` lines if neither format is recognised.
    """
    lines = output.split("\n")

    # --- pytest path: FAILURES section + short test summary info
    fail_start = next(
        (
            i
            for i, line in enumerate(lines)
            if "= FAILURES =" in line or "= ERRORS =" in line
        ),
        None,
    )
    summary_start = next(
        (i for i, line in enumerate(lines) if "short test summary info" in line),
        None,
    )
    if fail_start is not None:
        end = summary_start if summary_start is not None else len(lines)
        chunk = lines[fail_start:end]
        # Cap output length so a huge traceback doesn't dominate
        if len(chunk) > max_lines:
            chunk = (
                chunk[: max_lines // 2]
                + ["    ... (truncated) ..."]
                + chunk[-max_lines // 2 :]
            )
        for line in chunk:
            print(line)
        if summary_start is not None:
            # Print the short summary too — usually the most actionable bit
            print()
            for line in lines[summary_start:]:
                if line.startswith("="):
                    if "short test summary info" in line:
                        print(f"{Colors.RED}{line}{Colors.RESET}")
                        continue
                    # next "===" header ends the summary section
                    break
                print(line)
        return

    # --- unittest fallback
    in_error_section = False
    printed = False
    for line in lines:
        if line.startswith("FAIL:") or line.startswith("ERROR:"):
            in_error_section = True
            printed = True
            print(f"{Colors.RED}{line}{Colors.RESET}")
        elif in_error_section:
            if line.startswith("---") or line.startswith("==="):
                in_error_section = False
            print(line)

    if not printed:
        # Last-ditch: dump the tail
        print(
            f"{Colors.YELLOW}(no recognisable failure format — last "
            f"lines):{Colors.RESET}"
        )
        for line in lines[-max_lines:]:
            print(line)


def run_test_file(test_file: str) -> tuple[bool, str, float, dict]:
    """
    Run a single test file via pytest and return results.

    pytest exit codes (https://docs.pytest.org/en/stable/reference/exit-codes.html):
        0  all tests passed
        1  some tests failed
        2  test execution interrupted (Ctrl+C, internal error)
        3  internal error
        4  pytest command-line usage error
        5  no tests were collected

    Exit code 5 means the file is not a pytest module (e.g. a runnable
    validation script excluded via tests/conftest.py). For those files we
    fall back to executing them directly so their ``__main__`` block runs.

    Returns:
        Tuple of (success, output, duration, stats)
        stats is a dict with keys: tests_run, failures, errors, skipped
    """
    print(f"\n{Colors.BOLD}Running: {test_file}{Colors.RESET}")

    cwd = Path(__file__).parent
    start_time = time.time()

    # Files listed in tests/conftest.py:collect_ignore are not pytest modules
    # — invoking pytest on them crashes at fixture resolution. Run as script.
    if test_file in _SCRIPT_ONLY_FILES:
        print(f"{Colors.YELLOW}  (script-only — running directly){Colors.RESET}")
        result = subprocess.run(
            [sys.executable, test_file],
            capture_output=True,
            text=True,
            cwd=cwd,
        )
        duration = time.time() - start_time
        output = result.stdout + result.stderr
        stats = parse_test_output(output)
        success = result.returncode == 0
        if success:
            print(
                f"{Colors.GREEN}✓ PASSED{Colors.RESET} ({duration:.2f}s) — script-mode"
            )
        else:
            print(f"{Colors.RED}✗ FAILED{Colors.RESET} ({duration:.2f}s)")
            print(f"  exit={result.returncode}")
        return success, output, duration, stats

    result = subprocess.run(
        [sys.executable, "-m", "pytest", test_file, "-v", "--tb=short", "--no-header"],
        capture_output=True,
        text=True,
        cwd=cwd,
    )
    duration = time.time() - start_time
    output = result.stdout + result.stderr

    # Exit code 5 = no tests collected. Some files are runnable scripts whose
    # functions don't match pytest's collection rules; fall back to direct exec.
    if result.returncode == 5:
        print(
            f"{Colors.YELLOW}  (no pytest collection — running as script){Colors.RESET}"
        )
        script_start = time.time()
        result = subprocess.run(
            [sys.executable, test_file],
            capture_output=True,
            text=True,
            cwd=cwd,
        )
        duration += time.time() - script_start
        output = result.stdout + result.stderr

    stats = parse_test_output(output)
    success = result.returncode == 0

    if success:
        if stats["tests_run"]:
            print(
                f"{Colors.GREEN}✓ PASSED{Colors.RESET} ({duration:.2f}s) — "
                f"{stats['tests_run']} tests"
            )
        else:
            # Script-mode pass: pytest collected nothing AND fallback exit was 0
            print(
                f"{Colors.GREEN}✓ PASSED{Colors.RESET} ({duration:.2f}s) — script-mode"
            )
    else:
        print(f"{Colors.RED}✗ FAILED{Colors.RESET} ({duration:.2f}s)")
        print(
            f"  Failures: {stats['failures']}, Errors: {stats['errors']}, "
            f"exit={result.returncode}"
        )

    return success, output, duration, stats


def parse_test_output(output: str) -> dict:
    """Parse unittest- or pytest-style output to extract statistics.

    Handles both:
    - unittest: ``Ran N tests in X.XXXs`` plus optional ``FAILED (failures=A,
    errors=B)``
    - pytest:   ``===== N passed, N failed, N error(s), N skipped in X.XXs =====``
    """
    import re

    stats = {"tests_run": 0, "failures": 0, "errors": 0, "skipped": 0}

    # --- pytest summary line (anchored, runs LAST so it wins on hybrid output)
    # Examples:
    #   "============= 15 passed, 5 errors in 3.71s ============="
    #   "==== 1 failed, 12 passed, 2 skipped, 1 warning in 4.50s ===="
    pytest_re = re.compile(r"^=+\s+(?P<body>[^=]+?)\s+in\s+[\d.]+s\s+=+\s*$")
    keyword_map = {
        "passed": None,  # contributes to tests_run
        "failed": "failures",
        "error": "errors",
        "errors": "errors",
        "skipped": "skipped",
        "deselected": None,  # ignore
        "xfailed": None,
        "xpassed": None,
        "warning": None,
        "warnings": None,
    }

    pytest_matched = False
    for line in output.split("\n"):
        m = pytest_re.match(line.strip())
        if not m:
            continue
        pytest_matched = True
        # reset on the LAST pytest summary line (final wins)
        local = {"passed": 0, "failures": 0, "errors": 0, "skipped": 0}
        for chunk in m.group("body").split(","):
            chunk = chunk.strip()
            parts = chunk.split()
            if len(parts) != 2:
                continue
            count_str, label = parts
            if not count_str.isdigit():
                continue
            count = int(count_str)
            target = keyword_map.get(label)
            if target is None and label == "passed":
                local["passed"] = count
            elif target is not None:
                local[target] = count
        local_total = (
            local["passed"] + local["failures"] + local["errors"] + local["skipped"]
        )
        stats = {
            "tests_run": local_total,
            "failures": local["failures"],
            "errors": local["errors"],
            "skipped": local["skipped"],
        }

    if pytest_matched:
        return stats

    # --- unittest fallback
    failed_summary_re = re.compile(r"^FAILED\s*\((.+)\)\s*$")
    for line in output.split("\n"):
        if line.startswith("Ran "):
            with contextlib.suppress(IndexError, ValueError):
                stats["tests_run"] = int(line.split()[1])
            continue
        m = failed_summary_re.match(line.strip())
        if not m:
            continue
        for item in m.group(1).split(","):
            item = item.strip()
            if "=" not in item:
                continue
            key, value = item.split("=", 1)
            key = key.strip()
            if key in stats:
                with contextlib.suppress(ValueError):
                    stats[key] = int(value.strip())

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
            f"\n{Colors.YELLOW}Warning: {len(UNIT_TEST_FILES) - len(existing_files)} "
            f"test file(s) not found{Colors.RESET}"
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
        f"  Total Tests: {total_tests} run, "
        f"{total_tests - total_failures - total_errors} passed"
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
            f"  {status}  {result['file']:<40} {result['stats']['tests_run']:>3} tests "
            f" {result['duration']:>6.2f}s"
        )

    # Show failed test details
    failed_results = [r for r in results if not r["success"]]
    if failed_results:
        print_header("FAILURE DETAILS")
        for result in failed_results:
            print(f"\n{Colors.RED}{Colors.BOLD}Failed: {result['file']}{Colors.RESET}")
            print_separator()
            print_failure_extract(result["output"])
            print()

    # Final status
    print_separator()
    if failed_files == 0:
        print(f"\n{Colors.GREEN}{Colors.BOLD}✓ ALL UNIT TESTS PASSED!{Colors.RESET}\n")
        return 0
    else:
        print(
            f"\n{Colors.RED}{Colors.BOLD}✗ {failed_files} TEST FILE(S) "
            f"FAILED{Colors.RESET}\n"
        )
        return 1


if __name__ == "__main__":
    sys.exit(main())
