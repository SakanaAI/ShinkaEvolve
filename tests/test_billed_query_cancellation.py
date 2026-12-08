"""Cancellation propagates with usage from replies already billed."""

import asyncio

import pytest

import shinka.llm.llm as llm_module
from shinka.llm.llm import AsyncLLMClient
from shinka.llm.providers import QueryResult
from shinka.llm.providers.errors import BilledCancellationError, EmptyResponseError
from cancellation_test_utils import observing_cancellation


def test_cancelled_batch_counts_success_and_billed_cancellation(monkeypatch):
    async def run():
        second_started = asyncio.Event()

        async def provider(msg, **kwargs):
            if msg == "success":
                return QueryResult("ok", msg, "sys", [], "gpt-5-mini", {}, 1, 1, cost=0.8)
            second_started.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError as exc:
                raise BilledCancellationError({"cost": 0.5}) from exc

        monkeypatch.setattr(llm_module, "query_async", provider)
        client = AsyncLLMClient("gpt-5-mini", verbose=False)
        raised = []
        task = asyncio.create_task(
            observing_cancellation(
                client.batch_kwargs_query(2, ["success", "billed"], "sys"), raised
            )
        )
        await asyncio.wait_for(second_started.wait(), 2)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        (cancellation,) = raised
        assert isinstance(cancellation, BilledCancellationError)
        assert cancellation.cost == pytest.approx(1.3)

    asyncio.run(run())


@pytest.mark.parametrize("boundary", ["retry_delay", "next_request"])
@pytest.mark.parametrize("billed_replies", [1, 2])
def test_cancelled_query_carries_received_usage(monkeypatch, boundary, billed_replies):
    async def run():
        reached_boundary = asyncio.Event()
        calls = []

        async def provider(**kwargs):
            calls.append(kwargs)
            if len(calls) <= billed_replies:
                if len(calls) == billed_replies and boundary == "retry_delay":
                    reached_boundary.set()
                raise EmptyResponseError(
                    "no text",
                    None,
                    {
                        "cost": 0.5,
                        "input_cost": 0.1,
                        "output_cost": 0.4,
                        "input_tokens": 1000,
                        "output_tokens": 20,
                        "thinking_tokens": 20,
                    },
                )
            reached_boundary.set()
            await asyncio.Event().wait()

        real_sleep = asyncio.sleep

        async def retry_delay(seconds):
            if boundary == "retry_delay" and len(calls) == billed_replies:
                await real_sleep(60)

        monkeypatch.setattr(llm_module, "query_async", provider)
        monkeypatch.setattr(llm_module.asyncio, "sleep", retry_delay)
        client = AsyncLLMClient(model_names="gpt-5-mini", verbose=False)
        raised = []
        task = asyncio.create_task(
            observing_cancellation(client.query("msg", "sys"), raised)
        )
        await asyncio.wait_for(reached_boundary.wait(), 2)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert task.cancelled()
        (cancellation,) = raised
        assert isinstance(cancellation, BilledCancellationError)
        assert cancellation.cost == pytest.approx(0.5 * billed_replies)
        assert cancellation.cost_results["input_tokens"] == 1000 * billed_replies
        assert cancellation.cost_results["output_tokens"] == 20 * billed_replies
        assert cancellation.cost_results["num_total_queries"] == billed_replies
        assert len(calls) == billed_replies + (boundary == "next_request")

    asyncio.run(run())


def test_cancellation_without_received_usage_keeps_original_exception(monkeypatch):
    async def run():
        started = asyncio.Event()

        async def provider(**kwargs):
            started.set()
            await asyncio.Event().wait()

        monkeypatch.setattr(llm_module, "query_async", provider)
        client = AsyncLLMClient(model_names="gpt-5-mini", verbose=False)
        raised = []
        task = asyncio.create_task(
            observing_cancellation(client.query("msg", "sys"), raised)
        )
        await asyncio.wait_for(started.wait(), 2)
        task.cancel("stop requested")
        with pytest.raises(asyncio.CancelledError):
            await task
        (cancellation,) = raised
        assert cancellation.args == ("stop requested",)
        assert not isinstance(cancellation, BilledCancellationError)

    asyncio.run(run())
