from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest


def _load_evaluator():
    repo_root = Path(__file__).resolve().parents[1]
    module_path = repo_root / "examples" / "sine_approx_headless" / "evaluate.py"
    spec = importlib.util.spec_from_file_location("sine_approx_headless_eval", module_path)
    assert spec is not None
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_sine_approx_seed_scores_in_subprocess(tmp_path: Path) -> None:
    evaluator = _load_evaluator()
    seed_path = (
        Path(__file__).resolve().parents[1]
        / "examples"
        / "sine_approx_headless"
        / "initial.py"
    )
    results_dir = tmp_path / "results"

    evaluator.main(str(seed_path), str(results_dir))

    metrics = json.loads((results_dir / "metrics.json").read_text(encoding="utf-8"))
    correct = json.loads((results_dir / "correct.json").read_text(encoding="utf-8"))
    assert correct == {"correct": True, "error": ""}
    assert metrics["combined_score"] == pytest.approx(0.10452066243703832)
    assert metrics["private"]["num_points"] == 161


def test_sine_approx_polynomial_candidate_ignores_stdout_noise(tmp_path: Path) -> None:
    evaluator = _load_evaluator()
    candidate = tmp_path / "poly.py"
    candidate.write_text(
        "from __future__ import annotations\n\n"
        "# Polynomial approximation without calling math.sin(x)\n"
        "def approximate(x: float) -> float:\n"
        "    print('noisy debug stdout')\n"
        "    x2 = x * x\n"
        "    return x * (1.0 - x2 * (1.0 / 6.0 - x2 * (1.0 / 120.0 "
        "- x2 * (1.0 / 5040.0 - x2 / 362880.0))))\n",
        encoding="utf-8",
    )
    results_dir = tmp_path / "results"

    evaluator.main(str(candidate), str(results_dir))

    metrics = json.loads((results_dir / "metrics.json").read_text(encoding="utf-8"))
    correct = json.loads((results_dir / "correct.json").read_text(encoding="utf-8"))
    assert correct["correct"] is True
    assert metrics["combined_score"] > 0.97


@pytest.mark.parametrize(
    ("code", "expected_fragment"),
    [
        pytest.param(
            "import math as m\n"
            "_f = getattr(m, 's' + 'in')\n"
            "def approximate(x):\n"
            "    return _f(x)\n",
            "blocked",
            id="getattr-math-alias",
        ),
        pytest.param(
            "def approximate(x):\n"
            "    return __import__('ma' + 'th').cos(x - 1.5707963267948966)\n",
            "blocked builtin reference: __import__",
            id="dunder-import",
        ),
        pytest.param(
            "import cmath\n"
            "def approximate(x):\n"
            "    return cmath.exp(1j * x).imag\n",
            "blocked import: cmath",
            id="cmath-exp",
        ),
        pytest.param(
            "from scipy.special import sindg\n"
            "def approximate(x):\n"
            "    return float(sindg(x * 180.0 / 3.141592653589793))\n",
            "blocked import: scipy.special",
            id="scipy-import",
        ),
        pytest.param(
            "def approximate(x):\n"
            "    return ().__class__.__bases__[0]\n",
            "blocked attribute access: __class__",
            id="dunder-traversal",
        ),
        pytest.param(
            "def approximate(x):\n    return (\n",
            "syntax error",
            id="syntax-error",
        ),
    ],
)
def test_sine_approx_blocks_ast_bypasses(
    tmp_path: Path,
    code: str,
    expected_fragment: str,
) -> None:
    evaluator = _load_evaluator()
    candidate = tmp_path / "bypass.py"
    candidate.write_text(code, encoding="utf-8")
    results_dir = tmp_path / "results"

    evaluator.main(str(candidate), str(results_dir))

    metrics = json.loads((results_dir / "metrics.json").read_text(encoding="utf-8"))
    correct = json.loads((results_dir / "correct.json").read_text(encoding="utf-8"))
    assert correct["correct"] is False
    assert expected_fragment in correct["error"]
    assert metrics["combined_score"] == 0.0


def test_sine_approx_subprocess_strips_host_secret_env(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    evaluator = _load_evaluator()
    monkeypatch.setenv("OPENAI_API_KEY", "sk-parent-secret-value")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-parent-secret-value")

    isolated = evaluator._isolated_env()
    assert "OPENAI_API_KEY" not in isolated
    assert "ANTHROPIC_API_KEY" not in isolated

    # Verify the child subprocess itself does not inherit host API keys even if
    # _run_candidate is called directly without _source_violation.
    probe = tmp_path / "env_probe.py"
    probe.write_text(
        "import os\n"
        "def approximate(x: float) -> float:\n"
        "    if os.environ.get('OPENAI_API_KEY') or os.environ.get('ANTHROPIC_API_KEY'):\n"
        "        raise RuntimeError('secret leaked into child env')\n"
        "    return 0.0\n",
        encoding="utf-8",
    )
    estimates, error = evaluator._run_candidate(str(probe), [0.0, 0.5])
    assert error == ""
    assert estimates == [0.0, 0.0]


@pytest.mark.parametrize(
    ("code", "expected_fragment"),
    [
        pytest.param("approximate = 42\n", "missing callable approximate(x)", id="non-callable"),
        pytest.param(
            "def approximate(x: float) -> float:\n    return float('nan')\n",
            "non-finite or out-of-range output",
            id="nan-output",
        ),
        pytest.param(
            "def approximate(x: float) -> float:\n    return 25.0\n",
            "non-finite or out-of-range output",
            id="out-of-range",
        ),
        pytest.param(
            "def approximate(x: float) -> float:\n    raise ValueError('bad input')\n",
            "bad input",
            id="runtime-exception",
        ),
    ],
)
def test_sine_approx_handles_invalid_candidate_outputs(
    tmp_path: Path,
    code: str,
    expected_fragment: str,
) -> None:
    evaluator = _load_evaluator()
    candidate = tmp_path / "invalid.py"
    candidate.write_text(code, encoding="utf-8")
    results_dir = tmp_path / "results"

    evaluator.main(str(candidate), str(results_dir))

    metrics = json.loads((results_dir / "metrics.json").read_text(encoding="utf-8"))
    correct = json.loads((results_dir / "correct.json").read_text(encoding="utf-8"))
    assert correct["correct"] is False
    assert expected_fragment in correct["error"]
    assert metrics["combined_score"] == 0.0


def test_sine_approx_enforces_subprocess_timeout(tmp_path: Path) -> None:
    evaluator = _load_evaluator()
    candidate = tmp_path / "hang.py"
    candidate.write_text(
        "def approximate(x: float) -> float:\n"
        "    while True:\n"
        "        pass\n",
        encoding="utf-8",
    )
    estimates, error = evaluator._run_candidate(str(candidate), [0.0], timeout=0.2)
    assert estimates is None
    assert "timed out" in error
