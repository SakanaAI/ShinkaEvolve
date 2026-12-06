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


CALLS_MAIN = (
    "# EVOLVE-BLOCK-START\ndef solve():\n    return 1\n# EVOLVE-BLOCK-END\nmain()\n"
)


@pytest.mark.parametrize(
    "rewritten_footer",
    ["if __name__ == '__main__':\n    main()\n", "result = domain()\n"],
    ids=["footer indented under a new line", "footer ends a longer name"],
)
def test_footer_found_inside_a_line_is_not_cut_out_of_it(rewritten_footer):
    code = CALLS_MAIN.replace("return 1", "return 2").replace(
        "main()\n", rewritten_footer
    )

    assert _apply(code, CALLS_MAIN, "python") == (
        CALLS_MAIN.replace("return 1", "return 2"),
        1,
        None,
    )


def test_code_above_start_is_kept_when_the_footer_was_changed():
    code = "import math\n" + CALLS_MAIN.replace("return 1", "return math.pi").replace(
        "main()\n", "if __name__ == '__main__':\n    main()\n"
    )

    assert _apply(code, CALLS_MAIN, "python") == (
        CALLS_MAIN.replace("def solve", "import math\ndef solve").replace(
            "return 1", "return math.pi"
        ),
        1,
        None,
    )


SCALED = (
    "import math\n"
    "# EVOLVE-BLOCK-START\n"
    "def radius(x):\n"
    "    return x / 2\n"
    "# EVOLVE-BLOCK-END\n\n\n"
    "def run():\n"
    "    return radius(1.0)\n"
)
SCALED_REWRITE = SCALED.replace("import math\n", "import math\nK = 3\n").replace(
    "return x / 2", "return x / K"
)
SCALED_EXPECTED = SCALED.replace("def radius", "K = 3\ndef radius").replace(
    "return x / 2", "return x / K"
)


TRAILED_END = "    y = x / K\n    return y  # EVOLVE-BLOCK-END\n"


def test_statement_on_the_rewrites_end_marker_line_is_kept():
    code = SCALED_REWRITE.replace("    return x / K\n# EVOLVE-BLOCK-END\n", TRAILED_END)

    assert _apply(code, SCALED, "python") == (
        SCALED_EXPECTED.replace("    return x / K\n# EVOLVE-BLOCK-END\n", TRAILED_END),
        1,
        None,
    )


def test_statement_on_the_rewrites_end_marker_line_is_not_reordered():
    code = SCALED_REWRITE.replace(
        "    return x / K\n# EVOLVE-BLOCK-END\n",
        TRAILED_END + "\n\ndef half(x):\n    return x / 2\n",
    )

    assert _apply(code, SCALED, "python") == (
        SCALED.replace("    return x / 2\n# EVOLVE-BLOCK-END\n", TRAILED_END),
        1,
        None,
    )


def test_statement_on_the_originals_end_marker_line_is_replaced():
    original = SCALED.replace(
        "    return x / 2\n# EVOLVE-BLOCK-END\n",
        "    return x / 2  # EVOLVE-BLOCK-END\n",
    )
    code = SCALED_REWRITE.replace(
        "\n\ndef run", "def third(x):\n    return x / 3\n\n\ndef run"
    )

    assert _apply(code, original, "python") == (
        SCALED_EXPECTED.replace(
            "# EVOLVE-BLOCK-END\n",
            "def third(x):\n    return x / 3\n# EVOLVE-BLOCK-END\n",
        ),
        1,
        None,
    )


def test_text_between_markers_on_one_line_is_not_code():
    code = SCALED_REWRITE.replace(
        "# EVOLVE-BLOCK-START\ndef radius(x):\n    return x / K\n# EVOLVE-BLOCK-END\n",
        "def radius(x):\n"
        "    return x / K\n"
        "# EVOLVE-BLOCK-START pass # EVOLVE-BLOCK-END\n",
    )

    assert _apply(code, SCALED, "python") == (SCALED_EXPECTED, 1, None)


def test_block_comment_markers_keep_their_comment_opener():
    original = (
        "#include <cmath>\n\n"
        "/* EVOLVE-BLOCK-START */\n"
        "double radius(double x) { return x / 2; }\n"
        "/* EVOLVE-BLOCK-END */\n\n"
        "int main() { return radius(1.0) > 0 ? 0 : 1; }\n"
    )
    code = original.replace(
        "/* EVOLVE-BLOCK-START */\n",
        "static const double K = 3;\n\n/* EVOLVE-BLOCK-START */\n",
    ).replace("x / 2", "std::sqrt(x) / K")

    assert _apply(code, original, "cpp") == (
        original.replace(
            "/* EVOLVE-BLOCK-START */\n",
            "/* EVOLVE-BLOCK-START */\nstatic const double K = 3;\n\n",
        ).replace("x / 2", "std::sqrt(x) / K"),
        1,
        None,
    )


REPEATED = {
    "start marker kept on line 1 and added below the imports": (
        PY.replace(
            "import math\n\n\n", "import math\n\n\n# EVOLVE-BLOCK-START\n"
        ).replace("return x / 2", "return math.sqrt(x) / 2"),
        PY.replace("return x / 2", "return math.sqrt(x) / 2"),
    ),
    "end marker before a helper and after it": (
        PY.replace(
            "    return x / 2\n",
            "    return half(x)\n"
            "# EVOLVE-BLOCK-END\n\n\n"
            "def half(x):\n"
            "    return x / 2\n",
        ),
        PY.replace(
            "    return x / 2\n",
            "    return half(x)\n\n\ndef half(x):\n    return x / 2\n",
        ),
    ),
    "spare start marker trailing a statement": (
        PY.replace(
            "# EVOLVE-BLOCK-START\nimport math\n\n\n",
            "import math  # EVOLVE-BLOCK-START\n\n\n# EVOLVE-BLOCK-START\n",
        ).replace("return x / 2", "return math.sqrt(x) / 2"),
        PY.replace("return x / 2", "return math.sqrt(x) / 2"),
    ),
}


@pytest.mark.parametrize(("code", "expected"), REPEATED.values(), ids=REPEATED)
def test_repeated_marker_is_not_copied_into_the_region(code, expected):
    assert _apply(code, PY, "python") == (expected, 1, None)


def test_moved_markers_in_a_block_comment_language():
    original = (
        "# Title\n\n"
        "<!-- EVOLVE-BLOCK-START -->\n"
        "Intro.\n\n"
        "Body.\n"
        "<!-- EVOLVE-BLOCK-END -->\n\n"
        "Footer.\n"
    )
    code = (
        "# Title\n\n"
        "Intro, rewritten.\n\n"
        "<!-- EVOLVE-BLOCK-START -->\n"
        "Body, rewritten.\n"
        "<!-- EVOLVE-BLOCK-END -->\n\n"
        "Appendix.\n\n"
        "Footer.\n"
    )

    assert _apply(code, original, "markdown") == (
        original.replace("Intro.", "Intro, rewritten.").replace(
            "Body.\n", "Body, rewritten.\n\nAppendix.\n"
        ),
        1,
        None,
    )


def test_moved_markers_with_crlf_line_endings():
    original = PY.replace("\n", "\r\n")
    code, expected = (
        text.replace("\n", "\r\n") for text in MOVED["start below the imports"][1:3]
    )

    assert _apply(code, original, "python") == (expected, 1, None)


def test_code_after_the_end_marker_of_a_region_that_ends_the_file():
    original = PY.split("# EVOLVE-BLOCK-END\n")[0] + "# EVOLVE-BLOCK-END\n"
    code = original.replace("return x / 2", "return x / 3") + (
        "\n\nif __name__ == '__main__':\n    print(radius(1.0))\n"
    )

    assert _apply(code, original, "python") == (
        original.replace(
            "    return x / 2\n",
            "    return x / 3\n\n\n"
            "if __name__ == '__main__':\n"
            "    print(radius(1.0))\n",
        ),
        1,
        None,
    )


def test_program_with_several_regions_takes_only_the_code_between_markers():
    original = (
        "import math\n"
        "# EVOLVE-BLOCK-START\n"
        "def radius(x):\n"
        "    return x / 2\n"
        "# EVOLVE-BLOCK-END\n"
        "LIMIT = 1.0\n"
        "# EVOLVE-BLOCK-START\n"
        "def area(x):\n"
        "    return math.pi * radius(x) ** 2\n"
        "# EVOLVE-BLOCK-END\n"
        "print(area(LIMIT))\n"
    )
    code = original.replace("import math\n", "import math\nK = 3\n").replace(
        "return x / 2", "return x / K"
    )

    assert _apply(code, original, "python") == (
        original.replace("return x / 2", "return x / K"),
        1,
        None,
    )
