import ast
import math

import pytest
from radon.complexity import cc_visit_ast
from radon.metrics import h_visit_ast
from radon.raw import analyze as radon_raw_analyze
from shinka.database.complexity import (
    _NestingVisitor,
    analyze_code_metrics,
    analyze_cpp_complexity,
    analyze_python_complexity,
    max_nesting_depth,
)

RICH_PYTHON_PROGRAM = '''\
# Module header comment
"""Module docstring spanning
multiple lines.
"""

from typing import List


def standalone(xs: List[int], flag: bool = True) -> int:
    """Standalone function docstring."""
    total = 0
    for x in xs:
        if x > 0 and flag:
            total += x
        elif x < 0:
            total -= 1
        else:
            continue
    def inner_closure(v):
        if v > 0:
            return v * 2
        return 0
    if (val := standalone_helper(total)) is not None:
        return inner_closure(val)
    return total


def standalone_helper(x):
    assert x is not None and x >= 0
    return x + 1


class SampleRunner:
    """Class docstring."""

    def __init__(self, scale: float = 1.0):
        self.scale = scale

    def run(self, items):
        out = [y for y in items if y > 0 and y < 100]
        try:
            res = sum(out) / len(out)
        except ZeroDivisionError:
            res = 0.0
        else:
            res *= self.scale
        if res > 10:
            return f"high:{res:.2f}"
        return f"low:{res:.2f}"

    def describe(self):
        msg = """
        multiline string with : colon and ; semi and # hash
        """
        return msg.strip()


if __name__ == "__main__":
    x = 1; y = 2
    if x > 0: print(SampleRunner().run([1, 2, 3]))
'''


EDGE_CASE_SNIPPETS = [
    "",
    "   \n\n",
    "# only comment\n",
    '"""single line docstring"""\n',
    "x = 1 + \\\n    2\n",
    "x = 1; y = 2; z = 3\n",
    "if x: y = 1; z = 2\n",
    "if x: y = 1; z = items[1:2]\n",
    "if x:  # trailing comment\n    pass\n",
    'd = {\n    "k":\n    1,\n}\n',
    'x = (1 +\n     2)\n',
    's = f"plain {x}"\n',
    's = f"fmt {x:.3f}"\n',
    's = f"slice {arr[1:3]}"\n',
    's = "text with # not comment and : not colon and ; not semi"\n',
    "match cmd:\n    case ['go', direction]:\n        pass\n    case _:\n        pass\n",
    "async def worker(items):\n    async for item in items:\n        if item:\n            pass\n",
]


def _radon_reference_python(code_string: str) -> dict:
    tree = ast.parse(code_string)
    cc_results = cc_visit_ast(tree)
    total_cc = sum(block.complexity for block in cc_results)
    avg_cc = total_cc / len(cc_results) if cc_results else 0

    h_metrics = h_visit_ast(tree)
    halstead_total = h_metrics.total if h_metrics.total else None
    halstead_volume = halstead_total.volume if halstead_total else 1
    halstead_difficulty = halstead_total.difficulty if halstead_total else 0
    halstead_effort = halstead_total.effort if halstead_total else 0

    raw_metrics = radon_raw_analyze(code_string)
    loc = raw_metrics.loc
    lloc = raw_metrics.lloc
    comments = raw_metrics.comments

    mi = (
        171
        - 5.2 * (math.log2(halstead_volume) if halstead_volume > 0 else 0)
        - 0.23 * total_cc
        - 16.2 * (math.log2(loc) if loc > 0 else 0)
    )

    visitor = _NestingVisitor()
    visitor.visit(tree)
    nesting_depth = visitor.max_depth

    norm_cc = total_cc / 10
    norm_halstead = math.log2(halstead_volume + 1) / 10
    norm_loc = math.log2(loc + 1) / 10
    norm_nesting = nesting_depth / 5
    complexity_score = (
        0.4 * norm_cc + 0.4 * norm_halstead + 0.1 * norm_loc + 0.1 * norm_nesting
    )

    return {
        "cyclomatic_complexity": total_cc,
        "average_cyclomatic_complexity": avg_cc,
        "halstead_volume": halstead_volume,
        "halstead_difficulty": halstead_difficulty,
        "halstead_effort": halstead_effort,
        "lines_of_code": loc,
        "logical_lines_of_code": lloc,
        "comments": comments,
        "maintainability_index": mi,
        "max_nesting_depth": nesting_depth,
        "complexity_score": round(min(complexity_score, 1.0), 3),
    }


def test_python_complexity_matches_radon_on_rich_program():
    assert analyze_python_complexity(RICH_PYTHON_PROGRAM) == _radon_reference_python(
        RICH_PYTHON_PROGRAM
    )


@pytest.mark.parametrize("snippet", EDGE_CASE_SNIPPETS)
def test_python_complexity_matches_radon_on_edge_cases(snippet: str):
    assert analyze_python_complexity(snippet) == _radon_reference_python(snippet)


def test_max_nesting_depth_matches_visitor():
    tree = ast.parse(RICH_PYTHON_PROGRAM)
    visitor = _NestingVisitor()
    visitor.visit(tree)
    assert max_nesting_depth(RICH_PYTHON_PROGRAM) == visitor.max_depth


def test_cpp_complexity_handles_unmatched_closing_braces_and_boundaries():
    code = """\
// Leading comment
/* Block comment line */
void f() {
    int endif = 1;
    int before = 2;
    int If = 3;
}
}}
void g() {
    {
        for (int i = 0; i < 10; i++) {
            while (i > 0 ? 1 : 0) {
                break;
            }
        }
    }
}
"""
    metrics = analyze_cpp_complexity(code)
    # Decision keywords: If (1), for (1), while (1), '?' (1) -> 1 + 4 = 5.
    # Substrings 'endif' and 'before' must not match.
    assert metrics["cyclomatic_complexity"] == 5
    # Depth: f()=1, g()=1, inner {=2, for {=3, while {=4.
    # Leading unmatched '}}' between functions must clamp at 0 before g() opens.
    assert metrics["max_nesting_depth"] == 4
    assert metrics["lines_of_code"] == len(code.split("\n"))
    assert metrics["comments"] == 2


def test_python_fallback_and_generic_metrics():
    broken = "def broken(:\n    pass\n"
    assert analyze_code_metrics(broken, "python") == analyze_cpp_complexity(broken)
    assert analyze_code_metrics("a\n\n  b  \n", "text")["lines_of_code"] == 2
