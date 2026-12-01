"""A full rewrite keeps its code when the model moves the EVOLVE markers."""

import pytest

from shinka.edit import apply_full_patch

PY = (
    "# EVOLVE-BLOCK-START\n"
    "import math\n\n\n"
    "def radius(x):\n"
    "    return x / 2\n"
    "# EVOLVE-BLOCK-END\n\n\n"
    "def run():\n"
    "    return radius(1.0)\n"
)
GO = (
    'package main\n\nimport "fmt"\n\n'
    "// EVOLVE-BLOCK-START\n"
    "func score() int {\n\treturn 1\n}\n"
    "// EVOLVE-BLOCK-END\n\n"
    "func main() {\n\tfmt.Println(score())\n}\n"
)

MOVED = {
    "start below the imports": (
        PY,
        "import math\n\n"
        "# EVOLVE-BLOCK-START\n"
        "def radius(x):\n"
        "    return math.sqrt(x) / 2\n"
        "# EVOLVE-BLOCK-END\n\n\n"
        "def run():\n"
        "    return radius(1.0)\n",
        PY.replace("import math\n\n\n", "import math\n\n").replace(
            "return x / 2", "return math.sqrt(x) / 2"
        ),
        "python",
    ),
    "markers inside the function": (
        PY,
        "import math\n\n\n"
        "def radius(x):\n"
        "    # EVOLVE-BLOCK-START\n"
        "    r = math.sqrt(x)\n"
        "    return r / 2\n"
        "    # EVOLVE-BLOCK-END\n\n\n"
        "def run():\n"
        "    return radius(1.0)\n",
        PY.replace("    return x / 2\n", "    r = math.sqrt(x)\n    return r / 2\n"),
        "python",
    ),
    "helper after the end marker": (
        PY,
        "# EVOLVE-BLOCK-START\n"
        "import math\n\n\n"
        "def radius(x):\n"
        "    return half(math.sqrt(x))\n"
        "# EVOLVE-BLOCK-END\n\n\n"
        "def half(x):\n"
        "    return x / 2\n\n\n"
        "def run():\n"
        "    return radius(1.0)\n",
        PY.replace(
            "    return x / 2\n",
            "    return half(math.sqrt(x))\n\n\ndef half(x):\n    return x / 2\n",
        ),
        "python",
    ),
    "helper above the start marker, after a fixed header": (
        GO,
        'package main\n\nimport "fmt"\n\n'
        "func twice(x int) int {\n\treturn 2 * x\n}\n\n"
        "// EVOLVE-BLOCK-START\n"
        "func score() int {\n\treturn twice(1)\n}\n"
        "// EVOLVE-BLOCK-END\n\n"
        "func main() {\n\tfmt.Println(score())\n}\n",
        GO.replace(
            "func score() int {\n\treturn 1\n}\n",
            "func twice(x int) int {\n\treturn 2 * x\n}\n\n"
            "func score() int {\n\treturn twice(1)\n}\n",
        ),
        "go",
    ),
}


def _apply(code: str, original: str, language: str):
    reply = f"<NAME>\nrewrite\n</NAME>\n\n<CODE>\n```{language}\n{code}```\n</CODE>"
    updated, num_applied, _, error, _, _ = apply_full_patch(
        patch_str=reply, original_str=original, language=language, verbose=False
    )
    return updated, num_applied, error


@pytest.mark.parametrize(
    ("original", "code", "expected", "language"), MOVED.values(), ids=MOVED
)
def test_code_outside_moved_markers_is_kept(original, code, expected, language):
    updated, num_applied, error = _apply(code, original, language)

    assert error is None
    assert num_applied == 1
    assert updated == expected


def test_markers_in_place_take_the_code_between_them():
    code = PY.replace("return x / 2", "return x / 3")

    assert _apply(code, PY, "python") == (code, 1, None)


def test_changed_fixed_header_is_not_read_as_moved_code():
    code = MOVED["helper above the start marker, after a fixed header"][1].replace(
        'import "fmt"', 'import (\n\t"fmt"\n\t"math"\n)'
    )

    updated, num_applied, error = _apply(code, GO, "go")

    assert error is None
    assert num_applied == 1
    assert updated == GO.replace("return 1", "return twice(1)")
