from __future__ import annotations

import argparse
import ast
import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path


BLOCKED_IMPORT_ROOTS = frozenset(
    {
        "builtins",
        "cmath",
        "ctypes",
        "importlib",
        "jax",
        "math",
        "mpmath",
        "numpy",
        "os",
        "pylab",
        "scipy",
        "subprocess",
        "sympy",
        "sys",
        "torch",
    }
)

BLOCKED_TRIG_NAMES = frozenset(
    {
        "acos",
        "asin",
        "atan",
        "atan2",
        "cos",
        "cosh",
        "exp",
        "sin",
        "sinc",
        "sinh",
        "tan",
        "tanh",
    }
)

BLOCKED_DYNAMIC_NAMES = frozenset(
    {
        "__import__",
        "breakpoint",
        "compile",
        "eval",
        "exec",
        "getattr",
        "globals",
        "input",
        "locals",
        "open",
        "vars",
    }
)

BLOCKED_DUNDER_ATTRS = frozenset(
    {
        "__builtins__",
        "__class__",
        "__dict__",
        "__globals__",
        "__import__",
        "__loader__",
        "__spec__",
        "__subclasses__",
    }
)

ALLOWLISTED_ENV_KEYS = (
    "COMSPEC",
    "LANG",
    "LC_ALL",
    "PATH",
    "PATHEXT",
    "SYSTEMROOT",
    "SystemRoot",
    "TEMP",
    "TMP",
    "TMPDIR",
    "WINDIR",
)

EVAL_TIMEOUT_SECONDS = 10.0

_SUBPROCESS_RUNNER = """
import contextlib
import importlib.util
import json
import math
import sys

out = sys.stdout
points = json.loads(sys.stdin.read())
program_path = sys.argv[1]

try:
    with contextlib.redirect_stdout(sys.stderr):
        spec = importlib.util.spec_from_file_location("program", program_path)
        if spec is None or spec.loader is None:
            raise ImportError(f"Could not load program: {program_path}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        approximate = getattr(module, "approximate", None)
        if not callable(approximate):
            payload = {"ok": False, "error": "missing callable approximate(x)"}
        else:
            estimates = []
            payload = None
            for x in points:
                estimate = float(approximate(x))
                if not math.isfinite(estimate) or abs(estimate) > 10.0:
                    payload = {
                        "ok": False,
                        "error": "non-finite or out-of-range output",
                    }
                    break
                estimates.append(estimate)
            if payload is None:
                payload = {"ok": True, "estimates": estimates}
except BaseException as exc:
    msg = str(exc) or type(exc).__name__
    payload = {"ok": False, "error": msg}

out.write(json.dumps(payload, allow_nan=False))
out.flush()
"""


def _isolated_env() -> dict[str, str]:
    env = {
        key: os.environ[key]
        for key in ALLOWLISTED_ENV_KEYS
        if key in os.environ
    }
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONNOUSERSITE"] = "1"
    return env


def _sample_points() -> list[float]:
    points = []
    for index in range(161):
        base = -math.pi + (2.0 * math.pi * index / 160.0)
        wobble = 0.007 * math.sin(index * 1.61803398875)
        points.append(max(-math.pi, min(math.pi, base + wobble)))
    return points


def _source_violation(source: str) -> str | None:
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        return f"syntax error: {exc.msg}"

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in BLOCKED_IMPORT_ROOTS:
                    return f"blocked import: {alias.name}"
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                return "blocked relative import"
            root = (node.module or "").split(".")[0]
            if root in BLOCKED_IMPORT_ROOTS:
                return f"blocked import: {node.module}"
            for alias in node.names:
                if (
                    alias.name == "*"
                    or alias.name in BLOCKED_TRIG_NAMES
                    or alias.name in BLOCKED_DYNAMIC_NAMES
                ):
                    return f"blocked imported symbol: {alias.name}"
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            if node.id in BLOCKED_DYNAMIC_NAMES or node.id == "__builtins__":
                return f"blocked builtin reference: {node.id}"
        elif isinstance(node, ast.Attribute):
            if node.attr in BLOCKED_DUNDER_ATTRS:
                return f"blocked attribute access: {node.attr}"
            if node.attr in ("sin", "sinc"):
                return f"blocked direct sine implementation: .{node.attr}"

    return None


def _run_candidate(
    program_path: str,
    points: list[float],
    timeout: float = EVAL_TIMEOUT_SECONDS,
) -> tuple[list[float] | None, str]:
    resolved_program = str(Path(program_path).resolve())
    with tempfile.TemporaryDirectory() as tmp_cwd:
        try:
            completed = subprocess.run(
                [sys.executable, "-I", "-B", "-c", _SUBPROCESS_RUNNER, resolved_program],
                input=json.dumps(points),
                capture_output=True,
                text=True,
                env=_isolated_env(),
                cwd=tmp_cwd,
                timeout=timeout,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return None, f"evaluation timed out after {timeout:g}s"

    if completed.returncode != 0:
        detail = completed.stderr.strip() or (
            f"candidate process exited with code {completed.returncode}"
        )
        return None, detail

    try:
        payload = json.loads(completed.stdout)
    except json.JSONDecodeError:
        detail = completed.stderr.strip() or "invalid JSON from candidate runner"
        return None, detail

    if not isinstance(payload, dict) or not payload.get("ok"):
        error_msg = (
            str(payload.get("error"))
            if isinstance(payload, dict) and payload.get("error")
            else "candidate evaluation failed"
        )
        return None, error_msg

    raw_estimates = payload.get("estimates")
    if not isinstance(raw_estimates, list) or len(raw_estimates) != len(points):
        return None, "candidate returned unexpected number of estimates"

    estimates = [float(value) for value in raw_estimates]
    for estimate in estimates:
        if not math.isfinite(estimate) or abs(estimate) > 10.0:
            return None, "non-finite or out-of-range output"

    return estimates, ""


def _evaluate(program_path: str) -> tuple[dict, bool, str]:
    source = Path(program_path).read_text(encoding="utf-8")
    violation = _source_violation(source)
    if violation:
        return _failure_metrics(violation), False, violation

    points = _sample_points()
    estimates, error = _run_candidate(program_path, points)
    if estimates is None:
        return _failure_metrics(error), False, error

    abs_errors = [
        abs(estimate - math.sin(x)) for x, estimate in zip(points, estimates)
    ]

    mae = sum(abs_errors) / len(abs_errors)
    rmse = math.sqrt(sum(error * error for error in abs_errors) / len(abs_errors))
    max_error = max(abs_errors)
    score = 1.0 / (1.0 + 4.0 * rmse + max_error)
    return (
        {
            "combined_score": score,
            "public": {
                "score": score,
                "mean_abs_error": mae,
                "rmse": rmse,
                "max_abs_error": max_error,
            },
            "private": {
                "num_points": len(abs_errors),
            },
        },
        True,
        "",
    )


def _failure_metrics(error: str) -> dict:
    return {
        "combined_score": 0.0,
        "public": {
            "score": 0.0,
            "mean_abs_error": 1e9,
            "rmse": 1e9,
            "max_abs_error": 1e9,
        },
        "private": {"error": error},
    }


def main(program_path: str, results_dir: str):
    metrics, correct, error = _evaluate(program_path)
    results_path = Path(results_dir)
    results_path.mkdir(parents=True, exist_ok=True)
    (results_path / "metrics.json").write_text(
        json.dumps(metrics, indent=2),
        encoding="utf-8",
    )
    (results_path / "correct.json").write_text(
        json.dumps({"correct": correct, "error": error}, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--program_path", required=True)
    parser.add_argument("--results_dir", required=True)
    args = parser.parse_args()
    main(args.program_path, args.results_dir)
