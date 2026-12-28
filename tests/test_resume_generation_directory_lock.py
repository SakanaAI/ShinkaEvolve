"""A leftover generation directory must not block resuming an unsettled generation."""

import asyncio
from pathlib import Path
from unittest.mock import AsyncMock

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
