"""Only the task that acquired .generation_lock may remove it."""

import asyncio
import logging
import threading
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from shinka.core.async_runner import FOLDER_PREFIX, ShinkaEvolveRunner


def _runner(tmp_path: Path):
    runner = object.__new__(ShinkaEvolveRunner)
    runner.results_dir = str(tmp_path)
    runner.lang_ext = "py"
    runner.verbose = False
    runner.meta_summarizer = None
    runner.total_proposals_generated = 0
    runner.assigned_generations = set()
    runner.active_proposal_tasks = {}
    runner._generate_evolved_proposal = AsyncMock(return_value="proposal")
    return runner


def test_duplicate_caller_does_not_remove_active_task_lock(tmp_path):
    gen_dir = tmp_path / f"{FOLDER_PREFIX}_1"
    gen_dir.mkdir()
    lock = gen_dir / ".generation_lock"
    lock.touch()

    runner = _runner(tmp_path)
    result = asyncio.run(runner._generate_proposal_async(1, "duplicate-task"))

    assert result is None
    runner._generate_evolved_proposal.assert_not_awaited()
    assert lock.exists()


def test_duplicate_caller_during_active_proposal_preserves_lock(tmp_path):
    gen_dir = tmp_path / f"{FOLDER_PREFIX}_1"
    lock = gen_dir / ".generation_lock"
    runner = _runner(tmp_path)

    async def run():
        entered = asyncio.Event()
        proceed = asyncio.Event()
        calls = []

        async def gated_proposal(*args, **kwargs):
            calls.append(1)
            if len(calls) == 1:
                entered.set()
                assert await asyncio.wait_for(proceed.wait(), timeout=5)
            return "proposal"

        runner._generate_evolved_proposal = gated_proposal
        active = asyncio.create_task(runner._generate_proposal_async(1, "task-a"))
        assert await asyncio.wait_for(entered.wait(), timeout=5)
        assert lock.exists()

        duplicate = await runner._generate_proposal_async(1, "task-b")
        assert duplicate is None
        assert lock.exists(), "duplicate caller must not remove the active lock"

        proceed.set()
        assert await active == "proposal"
        assert not lock.exists()
        assert len(calls) == 1

    asyncio.run(run())


def test_cancellation_before_lock_creation_does_not_leak_lock(tmp_path, monkeypatch):
    gen_dir = tmp_path / f"{FOLDER_PREFIX}_1"
    runner = _runner(tmp_path)
    entered = threading.Event()
    proceed = threading.Event()
    finished = threading.Event()

    async def run():
        loop = asyncio.get_running_loop()
        real_run_in_executor = loop.run_in_executor

        def gated_executor(executor, func, *args):
            if getattr(func, "__name__", "") == "sync_check_and_create_lock":

                def gated():
                    try:
                        entered.set()
                        assert proceed.wait(timeout=5)
                        return func(*args)
                    finally:
                        finished.set()

                return real_run_in_executor(executor, gated)
            return real_run_in_executor(executor, func, *args)

        monkeypatch.setattr(loop, "run_in_executor", gated_executor)
        task = asyncio.create_task(runner._generate_proposal_async(1, "task-1"))
        assert await asyncio.to_thread(entered.wait, 5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        # Release the worker only after the cancelled coroutine has finished
        # its cleanup: the lock is then created late by the abandoned worker.
        proceed.set()
        await asyncio.to_thread(finished.wait, 5)

    asyncio.run(run())

    assert not (gen_dir / ".generation_lock").exists()
    runner._generate_evolved_proposal.assert_not_awaited()


def test_cancellation_of_duplicate_caller_preserves_other_task_lock(
    tmp_path, monkeypatch
):
    gen_dir = tmp_path / f"{FOLDER_PREFIX}_1"
    gen_dir.mkdir()
    lock = gen_dir / ".generation_lock"
    lock.touch()
    runner = _runner(tmp_path)
    entered = threading.Event()
    proceed = threading.Event()
    finished = threading.Event()

    async def run():
        loop = asyncio.get_running_loop()
        real_run_in_executor = loop.run_in_executor

        def gated_executor(executor, func, *args):
            if getattr(func, "__name__", "") == "sync_check_and_create_lock":

                def gated():
                    try:
                        entered.set()
                        assert proceed.wait(timeout=5)
                        return func(*args)
                    finally:
                        finished.set()

                return real_run_in_executor(executor, gated)
            return real_run_in_executor(executor, func, *args)

        monkeypatch.setattr(loop, "run_in_executor", gated_executor)
        task = asyncio.create_task(runner._generate_proposal_async(1, "duplicate"))
        assert await asyncio.to_thread(entered.wait, 5)
        task.cancel()
        proceed.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        await asyncio.to_thread(finished.wait, 5)

    asyncio.run(run())

    assert lock.exists()
    runner._generate_evolved_proposal.assert_not_awaited()


def test_owned_lock_removed_externally_does_not_raise_on_cleanup(tmp_path, caplog):
    gen_dir = tmp_path / f"{FOLDER_PREFIX}_1"
    lock = gen_dir / ".generation_lock"
    runner = _runner(tmp_path)

    async def remove_lock(*args, **kwargs):
        lock.unlink()
        return "proposal"

    runner._generate_evolved_proposal = AsyncMock(side_effect=remove_lock)
    with caplog.at_level(logging.WARNING):
        result = asyncio.run(runner._generate_proposal_async(1, "task-1"))

    assert result == "proposal"
    assert not lock.exists()
    assert "Failed to cleanup lock file" not in caplog.text
