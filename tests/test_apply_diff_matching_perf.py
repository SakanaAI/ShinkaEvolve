"""Equivalence and regression tests for optimized diff matching and error search."""

import random

import pytest

from shinka.edit.apply_diff import (
    PatchError,
    _block_ratio_bounds,
    _clean_evolve_markers,
    _find_best_match_with_diff,
    _find_similar_lines,
    _iter_line_matches,
    _split_lines,
    apply_diff_patch,
    apply_search_replace,
)


def _reference_clean_evolve_markers(text: str) -> str:
    import re

    patterns = [
        r"^\s*#\s*EVOLVE-BLOCK-START\s*$",
        r"^\s*//\s*EVOLVE-BLOCK-START\s*$",
        r"^\s*!\s*EVOLVE-BLOCK-START\s*$",
        r"^\s*<!--\s*EVOLVE-BLOCK-START\s*-->\s*$",
        r"^\s*\(\*\s*EVOLVE-BLOCK-START\s*\*\)\s*$",
        r"^\s*EVOLVE-BLOCK-START\s*$",
        r"^\s*#\s*EVOLVE-BLOCK-END\s*$",
        r"^\s*//\s*EVOLVE-BLOCK-END\s*$",
        r"^\s*!\s*EVOLVE-BLOCK-END\s*$",
        r"^\s*<!--\s*EVOLVE-BLOCK-END\s*-->\s*$",
        r"^\s*\(\*\s*EVOLVE-BLOCK-END\s*\*\)\s*$",
        r"^\s*EVOLVE-BLOCK-END\s*$",
    ]
    out = text
    for pat in patterns:
        out = re.sub(pat, "", out, flags=re.MULTILINE)
    return out


@pytest.mark.parametrize(
    "text",
    [
        "def f(x):\n    return x + 1\n",
        "# EVOLVE-BLOCK-START\nx = 1\n# EVOLVE-BLOCK-END\n",
        "\n  # EVOLVE-BLOCK-START  \n\nx = 1\n  // EVOLVE-BLOCK-END\n",
        "! EVOLVE-BLOCK-START\n",
        "<!-- EVOLVE-BLOCK-START -->\nbody\n<!-- EVOLVE-BLOCK-END -->\n",
        "(* EVOLVE-BLOCK-START *)\nbody\n(* EVOLVE-BLOCK-END *)\n",
        "EVOLVE-BLOCK-START\nbody\nEVOLVE-BLOCK-END\n",
        "# EVOLVE-BLOCK-START extra\nnot a pure marker\n",
    ],
)
def test_clean_evolve_markers_matches_reference_across_all_styles(text: str):
    assert _clean_evolve_markers(text) == _reference_clean_evolve_markers(text)


def test_split_lines_matches_boundary_cuts():
    text = "a = 1 # EVOLVE-BLOCK-START b = 2\nc = 3 # EVOLVE-BLOCK-END d = 4"
    start_pos = text.index(" b = 2")
    end_pos = text.index(" d = 4")
    lines, starts = _split_lines(text, [start_pos, end_pos, start_pos])
    assert starts == sorted(starts)
    assert [text[s : s + len(line)] for s, line in zip(starts, lines)] == lines
    assert " b = 2" in lines
    assert "c = 3 # EVOLVE-BLOCK-END" in lines
    assert " d = 4" in lines


def test_lazy_tier_matching_preserves_immutable_priority_and_all_looseness_tiers():
    # Literal immutable match (looseness=0) must prevent falling back to an
    # indented editable match (looseness=2).
    code = (
        "x = 1\n"
        "return x\n"
        "# EVOLVE-BLOCK-START\n"
        "def run():\n"
        "    x = 1\n"
        "    return x\n"
        "# EVOLVE-BLOCK-END\n"
    )
    patch = "<<<<<<< SEARCH\nx = 1\nreturn x\n=======\nx = 2\nreturn x\n>>>>>>> REPLACE"
    with pytest.raises(PatchError, match="outside EVOLVE-BLOCK"):
        apply_search_replace(patch, code)

    # Comment-stripped match (looseness=1) succeeds inside editable region.
    comment_code = (
        "# EVOLVE-BLOCK-START\n"
        "def f():\n"
        "    a = 1  # trailing note\n"
        "    b = a + 2  # another note\n"
        "    c = b + 3  # untouched tail\n"
        "    return c\n"
        "# EVOLVE-BLOCK-END\n"
    )
    comment_patch = (
        "<<<<<<< SEARCH\n"
        "    a = 1\n"
        "    b = a + 2\n"
        "=======\n"
        "    a = 10\n"
        "    b = a + 2\n"
        ">>>>>>> REPLACE"
    )
    updated, count = apply_search_replace(comment_patch, comment_code)
    assert count == 1
    assert "    a = 10\n    b = a + 2  # another note" in updated
    assert "    c = b + 3  # untouched tail" in updated

    # Missing first-line indentation (looseness=3).
    indent_code = (
        "# EVOLVE-BLOCK-START\n"
        "def f():\n"
        "    alpha = 1\n"
        "    beta = 2\n"
        "# EVOLVE-BLOCK-END\n"
    )
    indent_patch = (
        "<<<<<<< SEARCH\n"
        "alpha = 1\n"
        "    beta = 2\n"
        "=======\n"
        "alpha = 9\n"
        "    beta = 2\n"
        ">>>>>>> REPLACE"
    )
    updated2, count2 = apply_search_replace(indent_patch, indent_code)
    assert count2 == 1
    assert "    alpha = 9\n    beta = 2" in updated2


@pytest.mark.parametrize("trailing_nl", [True, False])
def test_block_ratio_bounds_ascii_fast_path_matches_counter_reference(trailing_nl: bool):
    rng = random.Random(42)
    vocab = [
        "def step(x, y):",
        "    return x * 2 + y",
        "    acc = x - y",
        "",
        "    # comment: alpha beta gamma",
        "for i in range(n):",
        "    total += acc",
    ]
    lines = [rng.choice(vocab) for _ in range(80)]
    original = "\n".join(lines) + ("\n" if trailing_nl else "")
    search_lines = [rng.choice(vocab) for _ in range(5)]
    search_block = "\n".join(search_lines)

    fast_bounds = _block_ratio_bounds(search_block, lines, len(search_lines), original)
    assert len(fast_bounds) == len(lines) - len(search_lines) + 1

    for bound, neg_start in fast_bounds:
        start = -neg_start
        cand = "\n".join(lines[start : start + len(search_lines)])
        expected = sum(
            min(search_block.count(ch), cand.count(ch))
            for ch in set(search_block)
        )
        expected_ratio = (2.0 * expected) / (len(search_block) + len(cand))
        assert bound == pytest.approx(expected_ratio, abs=1e-12)


def test_find_similar_lines_and_best_match_exact_equivalence():
    import difflib

    lines = [
        "def compute_score(xs, weights):",
        "    total = 0.0",
        "    for x, w in zip(xs, weights):",
        "        total += x * w",
        "    return total / len(xs)",
        "# Unicode line: café résumé naïve",
    ] * 35
    original = "\n".join(lines) + "\n"

    query = "def compute_score(vals, weights):"
    sim = _find_similar_lines(query, original, max_suggestions=3)
    expected_sim = sorted(
        [
            (line, i + 1, difflib.SequenceMatcher(None, query, line.strip()).ratio())
            for i, line in enumerate(lines)
            if line.strip()
            and difflib.SequenceMatcher(None, query, line.strip()).ratio() > 0.6
        ],
        key=lambda x: x[2],
        reverse=True,
    )[:3]
    assert sim == [(line, num) for line, num, _ in expected_sim]

    # Multi-line block exceeding 200 chars to exercise SequenceMatcher autojunk parity.
    search_block = "\n".join(lines[:6]).replace("weights", "weight_vec")
    found = _find_best_match_with_diff(search_block, original)
    assert found is not None
    assert found[1] >= 1

    # Non-ASCII block takes the Counter fallback cleanly.
    unicode_search = "café résumé naïve\nreturn total / len(xs)"
    bounds = _block_ratio_bounds(unicode_search, lines, 2, original)
    assert len(bounds) == len(lines) - 1
    assert all(0.0 <= b <= 1.0 for b, _ in bounds)


def test_marker_only_search_and_empty_insertion_behavior():
    single = "# EVOLVE-BLOCK-START\nx = 1\n# EVOLVE-BLOCK-END\n"
    double = (
        "# EVOLVE-BLOCK-START\nx = 1\n# EVOLVE-BLOCK-END\n"
        "# EVOLVE-BLOCK-START\ny = 2\n# EVOLVE-BLOCK-END\n"
    )
    empty_patch = "<<<<<<< SEARCH\n\n=======\nx = 2\n>>>>>>> REPLACE"
    start_marker_patch = "<<<<<<< SEARCH\n# EVOLVE-BLOCK-START\n=======\n# EVOLVE-BLOCK-START\n>>>>>>> REPLACE"
    end_marker_patch = "<<<<<<< SEARCH\n# EVOLVE-BLOCK-END\n=======\n# EVOLVE-BLOCK-END\n>>>>>>> REPLACE"

    # Empty SEARCH appends on single region.
    out, n, _, err, _, _ = apply_diff_patch(empty_patch, single, verbose=False)
    assert err is None and n == 1 and "x = 2" in out

    # Marker-only START raises even on a single region; marker-only END raises on multi-region.
    out2, n2, _, err2, _, _ = apply_diff_patch(start_marker_patch, single, verbose=False)
    assert err2 is not None and n2 == 0 and "only EVOLVE-BLOCK markers" in err2

    out3, n3, _, err3, _, _ = apply_diff_patch(end_marker_patch, double, verbose=False)
    assert err3 is not None and n3 == 0 and "only EVOLVE-BLOCK markers" in err3

    # Direct _iter_line_matches keeps exact looseness ordering.
    matches = list(
        _iter_line_matches(
            "x = 1",
            single,
            [single.index("x = 1"), single.index("# EVOLVE-BLOCK-END")],
            ("#",),
        )
    )
    assert len(matches) == 1 and matches[0].looseness == 0
