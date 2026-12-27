import textwrap
from pathlib import Path
from typing import Optional, Tuple

from shinka.core import run_shinka_eval


def _write_program(tmp_path: Path, source: str) -> str:
    program_path = tmp_path / "program_fallback.py"
    program_path.write_text(textwrap.dedent(source), encoding="utf-8")
    return str(program_path)


def test_mid_evaluation_exception_fills_validation_fallback(tmp_path: Path) -> None:
    program_path = _write_program(
        tmp_path,
        """
        def run_experiment(seed):
            return seed
        """,
    )

    def validate_result(result: int) -> Tuple[bool, Optional[str]]:
        raise RuntimeError("validator blew up")

    metrics, correct, error_msg = run_shinka_eval(
        program_path=program_path,
        results_dir=str(tmp_path / "mid_eval"),
        experiment_fn_name="run_experiment",
        num_runs=1,
        validate_fn=validate_result,
        verbose=False,
    )

    assert correct is False
    assert error_msg == "validator blew up"
    # One run finished before the validator raised: report it as invalid with
    # the exception as its validation error instead of the bare defaults.
    assert metrics["num_valid_runs"] == 0
    assert metrics["num_invalid_runs"] == 1
    assert metrics["all_validation_errors"] == ["validator blew up"]


def test_load_failure_fills_empty_validation_fallback(tmp_path: Path) -> None:
    program_path = _write_program(
        tmp_path,
        """
        def other_function(seed):
            return seed
        """,
    )

    metrics, correct, error_msg = run_shinka_eval(
        program_path=program_path,
        results_dir=str(tmp_path / "load_failure"),
        experiment_fn_name="run_experiment",
        num_runs=2,
        validate_fn=lambda result: (True, None),
        verbose=False,
    )

    assert correct is False
    assert error_msg is not None and "run_experiment" in error_msg
    # No run finished, so nothing is counted as an invalid run.
    assert metrics["num_valid_runs"] == 0
    assert metrics["num_invalid_runs"] == 0
    assert len(metrics["all_validation_errors"]) == 1
    assert "run_experiment" in metrics["all_validation_errors"][0]


def test_caller_defaults_override_computed_validation_fallback(tmp_path: Path) -> None:
    program_path = _write_program(
        tmp_path,
        """
        def other_function(seed):
            return seed
        """,
    )

    metrics, correct, _ = run_shinka_eval(
        program_path=program_path,
        results_dir=str(tmp_path / "caller_defaults"),
        experiment_fn_name="run_experiment",
        num_runs=2,
        validate_fn=lambda result: (True, None),
        default_metrics_on_error={
            "combined_score": -1.0,
            "num_invalid_runs": 9,
            "all_validation_errors": ["caller supplied"],
        },
        verbose=False,
    )

    assert correct is False
    assert metrics["combined_score"] == -1.0
    assert metrics["num_invalid_runs"] == 9
    assert metrics["all_validation_errors"] == ["caller supplied"]
