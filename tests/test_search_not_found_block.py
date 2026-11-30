"""The SEARCH-not-found hint names the block that scoring every block would."""

import difflib
import random

from shinka.edit.apply_diff import _find_best_match_with_diff

# Few distinct lines, so many blocks tie and ratios land on both sides of 0.7.
LINES = ["x = 1", "x = 2", "    return x", "    return y", "for i in range(n):", ""]


def _score_every_block(search_text: str, original_text: str):
    """First block with the highest ratio above 0.7, as (lines, 1-based start)."""
    search_lines = search_text.strip().splitlines()
    original_lines = original_text.splitlines()
    size = len(search_lines)
    best, best_ratio = None, 0.7
    for start in range(len(original_lines) - size + 1 if size else 0):
        block = original_lines[start : start + size]
        ratio = difflib.SequenceMatcher(
            None, "\n".join(search_lines), "\n".join(block)
        ).ratio()
        if ratio > best_ratio:
            best, best_ratio = (block, start + 1), ratio
    return best


def test_best_block_is_the_one_scoring_every_block_finds():
    rng = random.Random(0)
    found_some = found_none = 0

    for _ in range(500):
        lines = [rng.choice(LINES) for _ in range(rng.randint(0, 40))]
        search_lines = [rng.choice(LINES) for _ in range(rng.randint(1, 6))]
        if rng.random() < 0.5:
            search_lines = [line.replace("x", "xs") for line in search_lines]
        search, original = "\n".join(search_lines), "\n".join(lines)

        found = _find_best_match_with_diff(search, original)
        expected = _score_every_block(search, original)

        assert (found[:2] if found else None) == expected
        found_some += expected is not None
        found_none += expected is None

    assert found_some > 100 and found_none > 100


def test_close_match_is_found_without_scoring_every_block(monkeypatch):
    lines = [f"value_{i} = compute(arg_{i}, scale={i})" for i in range(400)]
    search = "\n".join(lines[200:210]).replace("compute", "calculate")
    scored = 0
    ratio = difflib.SequenceMatcher.ratio

    def counting_ratio(matcher):
        nonlocal scored
        scored += 1
        return ratio(matcher)

    monkeypatch.setattr(difflib.SequenceMatcher, "ratio", counting_ratio)

    found = _find_best_match_with_diff(search, "\n".join(lines))

    assert found is not None and found[1] == 201
    assert scored < 20
