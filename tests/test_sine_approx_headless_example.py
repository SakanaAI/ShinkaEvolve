from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest


EXAMPLE_DIR = Path(__file__).resolve().parents[1] / "examples" / "sine_approx_headless"
SEED_SCORE = 0.10452066243703832


def _load_evaluator():
    module_path = EXAMPLE_DIR / "evaluate.py"
    spec = importlib.util.spec_from_file_location("sine_approx_headless_eval", module_path)
    assert spec is not None
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def _read_results(results_dir: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    metrics = json.loads((results_dir / "metrics.json").read_text(encoding="utf-8"))
    correct = json.loads((results_dir / "correct.json").read_text(encoding="utf-8"))
    return metrics, correct


def _evaluate_candidate(
    tmp_path: Path, source: str | bytes
) -> tuple[dict[str, Any], dict[str, Any]]:
    candidate = tmp_path / "candidate.py"
    if isinstance(source, bytes):
        candidate.write_bytes(source)
    else:
        candidate.write_text(source, encoding="utf-8")
    results_dir = tmp_path / "results"
    _load_evaluator().main(str(candidate), str(results_dir))
    return _read_results(results_dir)


def _assert_rejected(
    results: tuple[dict[str, Any], dict[str, Any]], expected_fragment: str
) -> None:
    metrics, correct = results
    assert correct["correct"] is False
    assert expected_fragment in correct["error"]
    assert metrics["combined_score"] == 0.0
    assert metrics["private"]["error"] == correct["error"]


def test_sine_approx_seed_score_is_unchanged(tmp_path: Path) -> None:
    results_dir = tmp_path / "results"

    _load_evaluator().main(str(EXAMPLE_DIR / "initial.py"), str(results_dir))

    metrics, correct = _read_results(results_dir)
    assert correct == {"correct": True, "error": ""}
    assert metrics["combined_score"] == pytest.approx(SEED_SCORE)
    assert metrics["private"]["num_points"] == 161


def test_sine_approx_command_line_writes_results(tmp_path: Path) -> None:
    results_dir = tmp_path / "results"

    subprocess.run(
        [
            sys.executable,
            str(EXAMPLE_DIR / "evaluate.py"),
            "--program_path",
            str(EXAMPLE_DIR / "initial.py"),
            "--results_dir",
            str(results_dir),
        ],
        check=True,
        timeout=60,
    )

    metrics, correct = _read_results(results_dir)
    assert correct == {"correct": True, "error": ""}
    assert metrics["combined_score"] == pytest.approx(SEED_SCORE)


def test_sine_approx_polynomial_candidate_ignores_stdout_noise(tmp_path: Path) -> None:
    metrics, correct = _evaluate_candidate(
        tmp_path,
        "from __future__ import annotations\n\n"
        "# Polynomial approximation without calling math.sin(x)\n"
        "def approximate(x: float) -> float:\n"
        "    print('noisy debug stdout')\n"
        "    x2 = x * x\n"
        "    return x * (1.0 - x2 * (1.0 / 6.0 - x2 * (1.0 / 120.0 "
        "- x2 * (1.0 / 5040.0 - x2 / 362880.0))))\n",
    )

    assert correct["correct"] is True
    assert metrics["combined_score"] > 0.97


@pytest.mark.parametrize(
    "code",
    [
        pytest.param(
            "import math\n"
            "def approximate(x):\n"
            "    y = x / math.pi\n"
            "    return 4.0 * y * (1.0 - abs(y))\n",
            id="math-constant",
        ),
        pytest.param(
            "from __future__ import annotations\n"
            "from math import floor, pi, sqrt\n"
            "from typing import List\n"
            "import math as m\n"
            "_ODD_TERMS: List[float] = [1.0, -1.0 / 6.0, 1.0 / 120.0, -1.0 / 5040.0]\n"
            "def approximate(x: float) -> float:\n"
            "    x = x - 2.0 * pi * floor((x + pi) / (2.0 * pi))\n"
            "    total = 0.0\n"
            "    for term in reversed(_ODD_TERMS):\n"
            "        total = total * x * x + term\n"
            "    return x * total + 0.0 * sqrt(m.fabs(x))\n"
            "if __name__ == '__main__':\n"
            "    print(approximate(1.0))\n",
            id="math-and-typing-names",
        ),
        pytest.param(
            "try:\n"
            "    import numpy as np\n"
            "except ImportError:\n"
            "    np = None\n"
            "def approximate(x):\n"
            "    return x - x * x * x / 6.0\n",
            id="optional-import-with-fallback",
        ),
        pytest.param(
            "def approximate(x):\n"
            "    vars = x * x\n"
            "    eval = 1.0 - vars / 6.0\n"
            "    return x * eval\n",
            id="locals-named-like-blocked-builtins",
        ),
        pytest.param(
            "class Cubic:\n"
            "    def __init__(self, scale):\n"
            "        self._scale = scale\n"
            "        self.__offset = 0.0\n"
            "    def at(self, x):\n"
            "        return x - x * x * x / self._scale + self.__offset\n"
            "_CUBIC = Cubic(6.0)\n"
            "def approximate(x):\n"
            "    return _CUBIC.at(x)\n",
            id="class-with-private-attributes",
        ),
        pytest.param(
            "_SOURCE = (__name__, __file__)\n"
            "def approximate(x):\n"
            "    return x - x * x * x / 6.0\n",
            id="module-name-and-file",
        ),
    ],
)
def test_sine_approx_accepts_candidates_within_the_rules(
    tmp_path: Path,
    code: str,
) -> None:
    metrics, correct = _evaluate_candidate(tmp_path, code)

    assert correct == {"correct": True, "error": ""}
    assert metrics["combined_score"] > SEED_SCORE


_SHIFTED_COSINE = "(x - 1.5707963267948966)"


@pytest.mark.parametrize(
    ("code", "expected_fragment"),
    [
        pytest.param(
            "import math as m\n"
            "_f = getattr(m, 's' + 'in')\n"
            "def approximate(x):\n"
            "    return _f(x)\n",
            "blocked builtin: getattr",
            id="getattr-math-alias",
        ),
        pytest.param(
            "def approximate(x):\n"
            f"    return __import__('ma' + 'th').cos{_SHIFTED_COSINE}\n",
            "blocked name: math.cos",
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
            "from random import _sin\n"
            "def approximate(x):\n"
            "    return _sin(x)\n",
            "blocked import: random",
            id="sine-reexported-by-random",
        ),
        pytest.param(
            "import statistics\n"
            "_m = statistics.math\n"
            "def approximate(x):\n"
            f"    return _m.cos{_SHIFTED_COSINE}\n",
            "blocked import: statistics",
            id="math-reexported-by-statistics",
        ),
        pytest.param(
            "import __main__\n"
            "def approximate(x):\n"
            f"    return __main__.math.cos{_SHIFTED_COSINE}\n",
            "blocked import: __main__",
            id="math-of-the-evaluator",
        ),
        pytest.param(
            "from . import helpers\n"
            "def approximate(x):\n"
            "    return helpers.sin(x)\n",
            "blocked relative import",
            id="relative-import",
        ),
        pytest.param(
            "from math import sin\n"
            "def approximate(x):\n"
            "    return sin(x)\n",
            "blocked name: math.sin",
            id="from-math-import-sin",
        ),
        pytest.param(
            "from math import *\n"
            "def approximate(x):\n"
            "    return sin(x)\n",
            "blocked name: math.*",
            id="from-math-import-star",
        ),
        pytest.param(
            "import math\n"
            "def approximate(x):\n"
            f"    return math.cos{_SHIFTED_COSINE}\n",
            "blocked name: math.cos",
            id="shifted-cosine",
        ),
        pytest.param(
            "import math as m\n"
            "_f = m\n"
            "def approximate(x):\n"
            f"    return _f.cos{_SHIFTED_COSINE}\n",
            "blocked name: math.cos",
            id="module-passed-as-value",
        ),
        pytest.param(
            "class Holder:\n"
            "    import math\n"
            "def approximate(x):\n"
            f"    return Holder.math.cos{_SHIFTED_COSINE}\n",
            "blocked name: math.cos",
            id="module-held-by-class",
        ),
        pytest.param(
            "import typing\n"
            "def approximate(x: \"__import__('math').sin(0.5)\"):\n"
            "    return typing.get_type_hints(approximate)['x']\n",
            "blocked name: typing.get_type_hints",
            id="annotation-evaluated-by-typing",
        ),
        pytest.param(
            "def approximate(x):\n"
            "    return eval(\"__import__('math').sin(x)\")\n",
            "blocked builtin: eval",
            id="eval-string",
        ),
        pytest.param(
            "_m = __loader__.load_module('math')\n"
            "def approximate(x):\n"
            f"    return _m.cos{_SHIFTED_COSINE}\n",
            "name '__loader__' is not defined",
            id="loader-of-builtins",
        ),
        pytest.param(
            "def approximate(x):\n"
            "    return ().__class__.__bases__[0]\n",
            "blocked attribute access: __bases__",
            id="dunder-traversal",
        ),
        pytest.param(
            "def approximate(x):\n"
            "    match x:\n"
            "        case object(__class__=cls):\n"
            "            return 0.0\n",
            "blocked attribute access: __class__",
            id="dunder-in-class-pattern",
        ),
        pytest.param(
            "def approximate(x):\n    return (\n",
            "syntax error",
            id="syntax-error",
        ),
    ],
)
def test_sine_approx_blocks_shortcuts_to_a_library_sine(
    tmp_path: Path,
    code: str,
    expected_fragment: str,
) -> None:
    _assert_rejected(_evaluate_candidate(tmp_path, code), expected_fragment)


@pytest.mark.parametrize(
    "source",
    [
        pytest.param(
            b"# coding: utf-7\n"
            b"def approximate(x):\n"
            b"    return x\n"
            b"#+AAo-from math import sin as approximate\n",
            id="utf-7-newline-in-comment",
        ),
        pytest.param(
            b"# coding: raw_unicode_escape\n"
            b"def approximate(x):\n"
            b"    return x\n"
            b"#\\u000afrom math import sin as approximate\n",
            id="escaped-newline-in-comment",
        ),
    ],
)
def test_sine_approx_checks_the_source_the_interpreter_runs(
    tmp_path: Path,
    source: bytes,
) -> None:
    # Read as UTF-8 the last line is a comment; decoded with the declared
    # encoding it holds a newline followed by an import of math.sin.
    _assert_rejected(_evaluate_candidate(tmp_path, source), "blocked name: math.sin")


def test_sine_approx_reads_the_declared_source_encoding(tmp_path: Path) -> None:
    metrics, correct = _evaluate_candidate(
        tmp_path,
        b"# coding: latin-1\n"
        b"# approximation fran\xe7aise\n"
        b"def approximate(x):\n"
        b"    return x\n",
    )

    assert correct == {"correct": True, "error": ""}
    assert metrics["combined_score"] == pytest.approx(SEED_SCORE)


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
        pytest.param(
            "def approximate(x: float) -> float:\n    raise ValueError\n",
            "ValueError",
            id="runtime-exception-without-message",
        ),
        pytest.param(
            "_table = [1.0 / 0.0]\ndef approximate(x: float) -> float:\n    return x\n",
            "division by zero",
            id="module-level-exception",
        ),
    ],
)
def test_sine_approx_handles_invalid_candidate_outputs(
    tmp_path: Path,
    code: str,
    expected_fragment: str,
) -> None:
    _assert_rejected(_evaluate_candidate(tmp_path, code), expected_fragment)
