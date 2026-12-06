"""Evaluate a candidate sine approximation for the headless example.

The task forbids calling a standard sine implementation. The checks here are
a guard-rail that keeps mutation models off that shortcut: a candidate can
import only the names in ``ALLOWED_IMPORTS``, cannot call the builtins in
``BLOCKED_BUILTINS`` and cannot read dunder attributes.

This is not a sandbox. The candidate runs inside this process, with its
environment and file access, and indirect routes to a library sine remain
(complex powers, for example).
"""

from __future__ import annotations

import argparse
import ast
import builtins
import importlib
import json
import math
from pathlib import Path
from types import ModuleType
from typing import Any, Callable


ALLOWED_IMPORTS: dict[str, frozenset[str]] = {
    "math": frozenset(
        {
            "ceil",
            "copysign",
            "e",
            "fabs",
            "factorial",
            "floor",
            "fmod",
            "fsum",
            "inf",
            "isclose",
            "isfinite",
            "isinf",
            "isnan",
            "nan",
            "pi",
            "remainder",
            "sqrt",
            "tau",
            "trunc",
        }
    ),
    "typing": frozenset(
        {
            "Any",
            "Callable",
            "Dict",
            "Final",
            "Iterable",
            "Iterator",
            "List",
            "Optional",
            "Sequence",
            "Tuple",
            "Union",
        }
    ),
}

# Builtins that would let a candidate get around the dunder attribute check.
BLOCKED_BUILTINS = frozenset({"compile", "eval", "exec", "getattr", "vars"})


class _GuardedModule:
    """Stand-in for an allowed module that exposes only its allowed names."""

    def __init__(self, module: ModuleType, names: frozenset[str]) -> None:
        self._module_name = module.__name__
        for name in names:
            setattr(self, name, getattr(module, name))

    def __getattr__(self, name: str) -> Any:
        raise AttributeError(_blocked_name(self._module_name, name))


_GUARDED_MODULES = {
    name: _GuardedModule(importlib.import_module(name), names)
    for name, names in ALLOWED_IMPORTS.items()
}


def _blocked_name(module_name: str, name: str) -> str:
    allowed = ", ".join(sorted(ALLOWED_IMPORTS[module_name]))
    return f"blocked name: {module_name}.{name} (allowed: {allowed})"


def _guarded_import(
    name: str,
    globals: Any = None,
    locals: Any = None,
    fromlist: tuple[str, ...] | None = (),
    level: int = 0,
) -> Any:
    """Import statement hook that hands candidates only the allowed names."""
    if level:
        raise ImportError("blocked relative import")
    if name == "__future__":
        return builtins.__import__(name, globals, locals, fromlist or (), level)
    module = _GUARDED_MODULES.get(name)
    if module is None:
        allowed = ", ".join(["__future__", *sorted(ALLOWED_IMPORTS)])
        raise ImportError(f"blocked import: {name} (allowed: {allowed})")
    for imported in fromlist or ():
        if imported not in ALLOWED_IMPORTS[name]:
            raise ImportError(_blocked_name(name, imported))
    return module


def _blocked_builtin(name: str) -> Callable[..., Any]:
    def blocked(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError(f"blocked builtin: {name}")

    return blocked


def _candidate_builtins() -> dict[str, Any]:
    candidate_builtins = {
        name: value for name, value in vars(builtins).items() if not _is_dunder(name)
    }
    candidate_builtins.update(
        {name: _blocked_builtin(name) for name in BLOCKED_BUILTINS}
    )
    candidate_builtins["__build_class__"] = builtins.__build_class__
    candidate_builtins["__import__"] = _guarded_import
    return candidate_builtins


def _is_dunder(name: str) -> bool:
    return name.startswith("__") and name.endswith("__")


def _sample_points() -> list[float]:
    points = []
    for index in range(161):
        base = -math.pi + (2.0 * math.pi * index / 160.0)
        wobble = 0.007 * math.sin(index * 1.61803398875)
        points.append(max(-math.pi, min(math.pi, base + wobble)))
    return points


def _source_violation(tree: ast.AST) -> str | None:
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            attributes = [node.attr]
        elif isinstance(node, ast.MatchClass):
            attributes = node.kwd_attrs
        else:
            continue
        for attribute in attributes:
            if _is_dunder(attribute):
                return f"blocked attribute access: {attribute}"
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

    namespace: dict[str, Any] = {
        "__name__": "program",
        "__file__": program_path,
        "__builtins__": _candidate_builtins(),
    }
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
