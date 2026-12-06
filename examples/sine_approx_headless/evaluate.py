from __future__ import annotations

import argparse
import ast
import json
import math
from pathlib import Path
from typing import Any, Callable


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


def _sample_points() -> list[float]:
    points = []
    for index in range(161):
        base = -math.pi + (2.0 * math.pi * index / 160.0)
        wobble = 0.007 * math.sin(index * 1.61803398875)
        points.append(max(-math.pi, min(math.pi, base + wobble)))
    return points


def _source_violation(tree: ast.AST) -> str | None:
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


def _load_approximate(program_path: str) -> Callable[[float], Any]:
    """Run the candidate module and return its ``approximate`` function.

    The tree that passed the source check is the one that runs, so the check
    and the interpreter cannot read the file differently.
    """
    tree = ast.parse(Path(program_path).read_bytes(), filename=program_path)
    violation = _source_violation(tree)
    if violation:
        raise ValueError(violation)

    namespace: dict[str, Any] = {"__name__": "program"}
    exec(compile(tree, program_path, "exec", dont_inherit=True), namespace)
    approximate = namespace.get("approximate")
    if not callable(approximate):
        raise ValueError("missing callable approximate(x)")
    return approximate


def _describe(exc: Exception) -> str:
    return str(exc) or type(exc).__name__


def _evaluate(program_path: str) -> tuple[dict, bool, str]:
    try:
        approximate = _load_approximate(program_path)
    except SyntaxError as exc:
        return _failure(f"syntax error: {exc.msg}")
    except Exception as exc:  # noqa: BLE001
        return _failure(_describe(exc))

    abs_errors = []
    for x in _sample_points():
        try:
            estimate = float(approximate(x))
        except Exception as exc:  # noqa: BLE001
            return _failure(_describe(exc))
        if not math.isfinite(estimate) or abs(estimate) > 10.0:
            return _failure("non-finite or out-of-range output")
        abs_errors.append(abs(estimate - math.sin(x)))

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


def _failure(error: str) -> tuple[dict, bool, str]:
    return _failure_metrics(error), False, error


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
