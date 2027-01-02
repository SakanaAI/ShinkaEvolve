"""Regression tests for MetaSummarizer and AsyncMetaSummarizer reliability fixes."""

import asyncio
from dataclasses import dataclass
from typing import List, Optional

import pytest

from shinka.core.async_summarizer import AsyncMetaSummarizer
from shinka.core.summarizer import MetaSummarizer, _render_prompt_template
from shinka.database import Program


@dataclass
class _Resp:
    content: str
    cost: float = 0.0


def _prog(
    pid: str,
    gen: int = 1,
    patch_name: Optional[str] = "patch",
    metadata: Optional[dict] = None,
    code: str = "def f():\n    return 1\n",
) -> Program:
    meta = metadata if metadata is not None else (
        {"patch_name": patch_name} if patch_name is not None else {}
    )
    return Program(
        id=pid,
        code=code,
        language="python",
        generation=gen,
        combined_score=float(gen),
        correct=True,
        metadata=meta,
    )


def test_sync_update_retains_failed_and_concurrently_added_programs():
    """Sync update_meta_memory must keep skipped Step-1 inputs and mid-update arrivals."""

    class SyncClient:
        def __init__(self, summarizer_ref):
            self.summarizer_ref = summarizer_ref
            self.query_responses = iter(
                [
                    _Resp("global insights", cost=0.2),
                    _Resp("1. Focus on vectorization", cost=0.3),
                ]
            )

        def get_kwargs(self):
            return {}

        def batch_kwargs_query_indexed(self, num_samples, msg, system_msg):
            # Summarize only program 0, skip program 1, and add a new program mid-call.
            self.summarizer_ref[0].add_evaluated_program(_prog("arrived", gen=3))
            return [(0, _Resp("summary-0", cost=0.1))]

        def query(self, msg, system_msg, llm_kwargs):
            return next(self.query_responses)

    holder = []
    client = SyncClient(holder)
    summarizer = MetaSummarizer(meta_llm_client=client)
    holder.append(summarizer)

    summarizer.add_evaluated_program(_prog("ok-prog", gen=1))
    summarizer.add_evaluated_program(_prog("skipped-prog", gen=2))

    recs, cost = summarizer.update_meta_memory()

    assert recs == "1. Focus on vectorization"
    assert cost == pytest.approx(0.6)
    assert summarizer.total_programs_processed == 1
    assert [p.id for p in summarizer.evaluated_since_last_meta] == [
        "skipped-prog",
        "arrived",
    ]


def test_async_update_removes_by_id_when_queue_mutates_during_await():
    """Reordering or prepending during await must not remove unrelated programs."""
    summarizer = MetaSummarizer(async_mode=True)
    summarizer.add_evaluated_program(_prog("first", gen=1))
    summarizer.add_evaluated_program(_prog("second", gen=2))

    class MutatingAsyncClient:
        async def batch_kwargs_query_indexed(self, num_samples, msg, system_msg):
            # Prepend a higher-priority item and drop "first" while Step 1 runs.
            summarizer.evaluated_since_last_meta = [
                _prog("prepended", gen=0),
                _prog("second", gen=2),
                _prog("appended", gen=3),
            ]
            return [(0, _Resp("summary-first", cost=0.1))]

        async def query(self, msg, system_msg):
            return _Resp("1. Keep going", cost=0.2)

    async_sum = AsyncMetaSummarizer(summarizer, MutatingAsyncClient())
    recs, _ = asyncio.run(async_sum.update_meta_memory_async())

    assert recs == "1. Keep going"
    # "first" was already gone; "prepended" at index 0 must NOT be mistakenly removed!
    assert summarizer.total_programs_processed == 0
    assert [p.id for p in summarizer.evaluated_since_last_meta] == [
        "prepended",
        "second",
        "appended",
    ]


def test_step1_handles_missing_or_none_metadata_patch_name():
    """Programs with metadata=None or missing patch_name must not raise KeyError."""

    class SyncBatchOnly:
        def batch_kwargs_query_indexed(self, num_samples, msg, system_msg):
            return [(i, _Resp(f"ok-{i}")) for i in range(num_samples)]

    class AsyncBatchOnly:
        async def batch_kwargs_query_indexed(self, num_samples, msg, system_msg):
            return [(i, _Resp(f"async-ok-{i}")) for i in range(num_samples)]

    p_none = Program(id="p-none", code="pass", generation=0, metadata=None)
    p_empty = Program(id="p-empty", code="pass", generation=1, metadata={})

    sync_sum = MetaSummarizer(meta_llm_client=SyncBatchOnly())
    summary, _ = sync_sum._step1_individual_summaries([p_none, p_empty])
    assert summary is not None
    assert "Patch Name unknown" in summary

    async_sum = AsyncMetaSummarizer(sync_sum, AsyncBatchOnly())
    async_summary, _, indices = asyncio.run(
        async_sum._step1_individual_summaries_async([p_none, p_empty])
    )
    assert async_summary is not None
    assert indices == {0, 1}
    assert "Patch Name unknown" in async_summary


def test_prompt_template_substitution_does_not_double_replace():
    """Code or summaries containing literal prompt placeholders must stay intact."""
    template = "A={a}\nB={b}\nC={c}"
    rendered = _render_prompt_template(
        template,
        {
            "{a}": "code uses '{b}' and '{c}' literally",
            "{b}": "PREV_B",
            "{c}": "BEST_C",
        },
    )
    assert rendered == "A=code uses '{b}' and '{c}' literally\nB=PREV_B\nC=BEST_C"


def test_sampled_recommendation_supports_bullets_and_parentheses(monkeypatch):
    """Bulleted (•, -, *) and parenthesized (1)) recommendations must parse cleanly."""
    summarizer = MetaSummarizer()

    bullet_text = "• Prefer vectorized NumPy\n  over Python loops\n• Cache repeated lookups"
    summarizer.meta_recommendations = bullet_text
    assert summarizer._count_recommendations(bullet_text) == 2

    monkeypatch.setattr("shinka.core.summarizer.random.choice", lambda items: items[0])
    sampled_bullet = summarizer.get_sampled_recommendation()
    assert sampled_bullet == "Prefer vectorized NumPy\n  over Python loops"

    paren_text = "1) First idea\n2) Second idea"
    summarizer.meta_recommendations = paren_text
    assert summarizer._count_recommendations(paren_text) == 2
    sampled_paren = summarizer.get_sampled_recommendation()
    assert sampled_paren == "First idea"


def test_add_evaluated_program_deduplicates_and_atomic_save(tmp_path):
    """Duplicate IDs are ignored even after list reassignment, and saves leave no stale .tmp."""
    summarizer = MetaSummarizer()
    summarizer.persist_state_in(str(tmp_path))

    summarizer.add_evaluated_program(_prog("p1", gen=1))
    summarizer.add_evaluated_program(_prog("p1", gen=1))
    assert [p.id for p in summarizer.evaluated_since_last_meta] == ["p1"]

    # Direct list reassignment still keeps O(1) deduplication synced.
    summarizer.evaluated_since_last_meta = [_prog("p2", gen=2)]
    summarizer.add_evaluated_program(_prog("p2", gen=2))
    summarizer.add_evaluated_program(_prog("p3", gen=3))
    assert [p.id for p in summarizer.evaluated_since_last_meta] == ["p2", "p3"]

    # Ensure no leftover temporary files remain after atomic save.
    leftover_tmps: List = list(tmp_path.glob("*.tmp"))
    assert leftover_tmps == []
