"""Failed background side effects must be queued for retry, not dropped."""

import asyncio
import time
from types import SimpleNamespace

from shinka.core.async_runner import (
    AsyncRunningJob,
    CompletedJobPersistResult,
    PersistedProgramEvent,
    ShinkaEvolveRunner,
)


def _event() -> PersistedProgramEvent:
    job = AsyncRunningJob(
        job_id="job-bg-retry",
        exec_fname="program.py",
        results_dir="results",
        start_time=time.time(),
        proposal_started_at=time.time(),
        evaluation_submitted_at=time.time(),
        generation=3,
    )
    return PersistedProgramEvent(
        job=job,
        program=SimpleNamespace(id="program-3", metadata={}),
        evaluation_finished_at=1.0,
        postprocess_started_at=2.0,
        postprocess_finished_at=3.0,
    )


def test_background_side_effect_failure_is_queued_for_retry():
    async def run():
        runner = object.__new__(ShinkaEvolveRunner)
        runner.side_effect_event_queue = asyncio.Queue()
        runner.failed_jobs_for_retry = {}
        runner.MAX_DB_RETRY_ATTEMPTS = 3
        runner._record_progress = lambda: None
        calls = []
        applied = []

        async def fail_once(event):
            calls.append(event)
            if len(calls) == 1:
                raise RuntimeError("transient maintenance failure")
            applied.append(event)

        runner._apply_persisted_program_side_effects = fail_once
        event = _event()
        worker = asyncio.create_task(runner._background_side_effect_worker_loop())
        await runner.side_effect_event_queue.put(event)
        await runner.side_effect_event_queue.put(None)
        await worker

        assert event.job in runner.failed_jobs_for_retry.values()
        assert event.job.db_retry_count == 1
        assert applied == []

        async def persist_completed_job(_job):
            return CompletedJobPersistResult(
                job=_job, success=True, persisted_event=event
            )

        runner._persist_completed_job = persist_completed_job
        runner._update_completed_generations = lambda: asyncio.sleep(0)
        runner._log_wandb_population_progress = lambda: None
        runner.slot_available = asyncio.Event()
        runner.submitted_jobs = {event.job.job_id: event.job}

        await runner._retry_failed_db_jobs()

        assert applied == [event]
        assert runner.failed_jobs_for_retry == {}

    asyncio.run(run())
