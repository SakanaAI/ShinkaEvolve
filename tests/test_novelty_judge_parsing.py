"""Tests for novelty verdict parsing, async single-check wiring, and top-k similarity logging."""

import asyncio
from dataclasses import dataclass
import logging
import random

import pytest

from shinka.core.async_novelty_judge import AsyncNoveltyJudge
from shinka.core.novelty_judge import (
    NoveltyJudge,
    _log_top_similarities,
    parse_novelty_response,
)
from shinka.database import Program


@dataclass
class _DummyResponse:
    content: object
    cost: float = 0.0


class _DummySyncLLM:
    def __init__(self, content, cost=0.05):
        self._content = content
        self._cost = cost

    def get_kwargs(self):
        return {}

    def query(self, msg, system_msg, llm_kwargs):
        return _DummyResponse(content=self._content, cost=self._cost)


class _DummyAsyncLLM:
    def __init__(self, content, cost=0.05):
        self._content = content
        self._cost = cost
        self.calls = []

    async def query(self, msg, system_msg):
        self.calls.append((msg, system_msg))
        return _DummyResponse(content=self._content, cost=self._cost)


def _make_program(pid="prog-1", code="def solve():\n    return 1\n"):
    return Program(id=pid, code=code, language="python", generation=1, island_idx=0)


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        ("NOVEL: meaningful algorithmic improvement", True),
        ("NOT_NOVEL: only variable names changed", False),
        ("NOT NOVEL: identical logic", False),
        ("not-novel: cosmetic formatting", False),
        ("**NOVEL**: uses a segment tree", True),
        ("**NOT_NOVEL**: same algorithm", False),
        ("- **NOVEL**: replaces O(n^2) scan with O(n log n) tree", True),
        ("- **NOT_NOVEL**: only adds comments", False),
        ("1. **NOVEL**: different data structure", True),
        ("2. **NOT_NOVEL**: duplicate implementation", False),
        ("### **NOVEL**\nIntroduces dynamic programming.", True),
        ("### **NOT_NOVEL**\nSame recurrence.", False),
        ("`NOVEL` - distinct heuristic", True),
        ("`NOT_NOVEL` - functionally identical", False),
        ("Verdict: NOVEL\nDifferent search strategy.", True),
        ("Verdict: NOT_NOVEL\nTrivial rename.", False),
        ("Analysis of both snippets...\n\nVerdict: **NOVEL**", True),
        ("Analysis of both snippets...\n\nDecision: **NOT_NOVEL**", False),
        ("NOVELTY: NOVEL", True),
        ("NOVELTY: NOT_NOVEL", False),
        ("NOVELTY: low - essentially identical", False),
        ("NOVELTY: none, duplicate of existing code", False),
        ("NOVEL: No, only whitespace changed", False),
        ("NOVEL - False, same behavior", False),
        ("NOVEL (duplicate of existing code)", False),
        ("Verdict: NOVEL: No, identical", False),
        ("NOVEL: This is not a duplicate and changes the solver.", True),
        ("### Verdict\n**NOVEL**", True),
        ("### Verdict\n**NOT_NOVEL**", False),
        ("Both snippets compute the same result.", False),
        ("", False),
        ("   \n\t  ", False),
    ],
)
def test_parse_novelty_response_variants(reply, expected):
    assert parse_novelty_response(reply) is expected


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        ("- **NOVEL**: replaces nested loops with prefix sums", True),
        ("NOVELTY: low - duplicate implementation", False),
        ("NOVEL: No, identical behavior", False),
        ("Verdict: **NOT_NOVEL**\nSame algorithm.", False),
    ],
)
def test_sync_and_async_judges_share_verdict_parsing(reply, expected):
    program = _make_program()

    sync_judge = NoveltyJudge(novelty_llm_client=_DummySyncLLM(reply))
    sync_is_novel, sync_expl, sync_cost = sync_judge.check_llm_novelty(
        "def solve():\n    return 2\n", program
    )
    assert sync_is_novel is expected
    assert sync_expl == reply
    assert sync_cost == pytest.approx(0.05)

    async_llm = _DummyAsyncLLM(reply)
    async_judge = AsyncNoveltyJudge(
        sync_novelty_judge=NoveltyJudge(language="python"),
        async_llm_client=async_llm,
    )
    async_is_novel, async_expl, async_cost = asyncio.run(
        async_judge._check_llm_novelty_async("def solve():\n    return 2\n", program)
    )
    assert async_is_novel is expected
    assert async_expl == reply
    assert async_cost == pytest.approx(0.05)


@pytest.mark.parametrize(
    ("reply", "expected_is_novel", "expected_cost"),
    [
        ("- **NOVEL**: distinct algorithm", True, 0.07),
        ("**NOT_NOVEL**: duplicate code", False, 0.03),
        (None, True, 0.04),
    ],
)
def test_async_single_novelty_check_uses_shared_prompt_and_parser(
    reply, expected_is_novel, expected_cost
):
    program = _make_program()
    parent = _make_program(pid="parent")
    async_llm = _DummyAsyncLLM(reply, cost=expected_cost)
    async_judge = AsyncNoveltyJudge(
        sync_novelty_judge=NoveltyJudge(language="python"),
        async_llm_client=async_llm,
    )

    is_novel, cost, explanation = asyncio.run(
        async_judge._single_novelty_check_async(
            "def solve():\n    return 2\n", program, parent
        )
    )

    assert is_novel is expected_is_novel
    assert cost == pytest.approx(expected_cost)
    assert len(async_llm.calls) == 1
    assert "def solve():" in async_llm.calls[0][0]
    if reply is not None:
        assert explanation == reply[:200]
    else:
        assert "empty" in explanation.lower()


def test_async_single_novelty_check_handles_missing_client():
    program = _make_program()
    async_judge = AsyncNoveltyJudge(
        sync_novelty_judge=NoveltyJudge(language="python"),
        async_llm_client=None,
    )

    is_novel, cost, explanation = asyncio.run(
        async_judge._single_novelty_check_async("x = 1", program, program)
    )

    assert is_novel is True
    assert cost == 0.0
    assert "no novelty llm configured" in explanation.lower()


def test_log_top_similarities_matches_sorted_top5_and_preserves_max(caplog):
    rng = random.Random(42)
    scores = [rng.random() for _ in range(500)]
    expected_max = max(scores)
    expected_top5 = [f"{s:.2f}" for s in sorted(scores, reverse=True)[:5]]

    with caplog.at_level(logging.INFO, logger="shinka.core.novelty_judge"):
        got_max = _log_top_similarities(scores)

    assert got_max == expected_max
    assert f"Top-5 similarity scores: {expected_top5}" in caplog.text

    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="shinka.core.novelty_judge"):
        got_max_quiet = _log_top_similarities(scores)

    assert got_max_quiet == expected_max
    assert caplog.text == ""


def test_async_assess_novelty_uses_running_loop_and_handles_formatted_verdict(
    tmp_path,
):
    exec_file = tmp_path / "candidate.py"
    exec_file.write_text("def solve():\n    return 99\n", encoding="utf-8")

    class _DummyAsyncDB:
        def __init__(self, scores, program):
            self._scores = scores
            self._program = program

        def compute_similarity_thread_safe(self, emb, island_idx):
            return self._scores

        def get_most_similar_program_thread_safe(self, emb, island_idx):
            return self._program

    db = _DummyAsyncDB([0.91, 0.97, 0.85, 0.94, 0.89, 0.99, 0.72], _make_program("sim"))
    async_judge = AsyncNoveltyJudge(
        sync_novelty_judge=NoveltyJudge(language="python", similarity_threshold=0.9),
        async_llm_client=_DummyAsyncLLM("- **NOVEL**: uses binary lifting", cost=0.09),
    )

    accepted, meta = asyncio.run(
        async_judge.assess_novelty_with_rejection_sampling_async(
            exec_fname=str(exec_file),
            code_embedding=[0.1, 0.2],
            parent_program=_make_program("parent"),
            db=db,
        )
    )

    assert accepted is True
    assert meta["max_similarity"] == pytest.approx(0.99)
    assert meta["novelty_checks_performed"] == 1
    assert meta["novelty_total_cost"] == pytest.approx(0.09)
