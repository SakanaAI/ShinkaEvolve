"""A leftover generation directory must not block resuming an unsettled generation."""

import asyncio
import os
import threading
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

import shinka.core.async_runner as async_runner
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


def test_resume_reuses_leftover_generation_directory(tmp_path):
    gen_dir = tmp_path / f"{FOLDER_PREFIX}_1"
    gen_dir.mkdir()
    (gen_dir / "diagnostic.txt").write_text("endpoint error", encoding="utf-8")

    runner = _runner(tmp_path)
    result = asyncio.run(runner._generate_proposal_async(1, "task-1"))

    assert result == "proposal"
    runner._generate_evolved_proposal.assert_awaited_once()
    assert not (gen_dir / ".generation_lock").exists()
    assert (gen_dir / "diagnostic.txt").read_text(encoding="utf-8") == "endpoint error"


def test_active_lock_still_blocks_duplicate_proposal_and_keeps_lock(tmp_path):
    gen_dir = tmp_path / f"{FOLDER_PREFIX}_1"
    gen_dir.mkdir()
    lock = gen_dir / ".generation_lock"
    lock.touch()

    runner = _runner(tmp_path)
    result = asyncio.run(runner._generate_proposal_async(1, "task-1"))

    assert result is None
    runner._generate_evolved_proposal.assert_not_awaited()
    assert lock.exists()


def test_cancellation_during_lock_acquisition_releases_lock(tmp_path, monkeypatch):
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
        proceed.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        await asyncio.to_thread(finished.wait, 5)

    asyncio.run(run())

    assert not (gen_dir / ".generation_lock").exists()
    runner._generate_evolved_proposal.assert_not_awaited()


def test_cancellation_after_lock_created_releases_lock(tmp_path, monkeypatch):
    gen_dir = tmp_path / f"{FOLDER_PREFIX}_1"
    runner = _runner(tmp_path)
    entered = threading.Event()
    proceed = threading.Event()
    real_open = os.open

    def gated_open(path, flags, *args, **kwargs):
        fd = real_open(path, flags, *args, **kwargs)
        if ".generation_lock" in str(path):
            entered.set()
            assert proceed.wait(timeout=5)
        return fd

    monkeypatch.setattr(async_runner.os, "open", gated_open)

    async def run():
        task = asyncio.create_task(runner._generate_proposal_async(1, "task-1"))
        assert await asyncio.to_thread(entered.wait, 5)
        task.cancel()
        proceed.set()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(run())

    assert not (gen_dir / ".generation_lock").exists()
    runner._generate_evolved_proposal.assert_not_awaited()
