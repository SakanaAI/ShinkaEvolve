"""A patch request that gives no program is a failed trial of its system prompt."""

import asyncio
from types import SimpleNamespace
from typing import Any, Optional

import pytest

from shinka.core import EvolutionConfig
from shinka.core.async_runner import ShinkaEvolveRunner
from shinka.database import DatabaseConfig, Program
from shinka.database.prompt_dbase import (
    SystemPromptConfig,
    SystemPromptDatabase,
    create_system_prompt,
)

UNUSABLE_ANSWERS = {
    "search-not-found": {"last_error_msg": "SEARCH text not found in editable regions"},
    "no-changes": {"last_error_msg": "No changes applied."},
    "no-code": {"last_error_msg": "Could not extract code from patch string"},
    "empty-reply": {"last_error_msg": "LLM response content was None."},
}
OTHER_FAILURES = {
    "endpoint": {
        "error_attempt": "401 invalid_api_key",
        "model_name": "gpt-5-mini",
        "endpoint_error": {"status_code": 401, "code": "invalid_api_key"},
        "non_retryable": True,
    },
    "output-limit": {
        "last_error_msg": "The model stopped at its output token limit",
        "non_retryable": True,
    },
    "exception": {"error_attempt": "Connection reset by peer"},
}


class _Proposals:
    """A runner reduced to proposal generation, with scripted patch results."""

    def __init__(self, patch_results: list, evolve_prompts: bool = True):
        self.patch_results = list(patch_results)
        self.settled: list[dict] = []
        self.prompt_db = SystemPromptDatabase(SystemPromptConfig(db_path=None))
        self.prompt = create_system_prompt("Evolved prompt")
        self.prompt_db.add(self.prompt)

        runner: Any = object.__new__(ShinkaEvolveRunner)
        runner.evo_config = EvolutionConfig(
            evolve_prompts=evolve_prompts,
            max_novelty_attempts=1,
            max_patch_resamples=len(self.patch_results),
        )
        runner.db_config = DatabaseConfig()
        runner.llm_selection = None
        runner.llm = SimpleNamespace(model_names=["gpt-5-mini"], model_sample_probs=None)
        runner.verbose = False
        runner.total_api_cost = 0.0
        runner.slot_available = asyncio.Event()
        runner.prompt_db = self.prompt_db
        runner.prompt_percentile_recompute_counter = 0
        parent = Program(id="parent", code="pass", generation=0, correct=True)

        async def sample(**kwargs):
            return parent, [], [], False

        async def run_patch(*args, **kwargs):
            failure = self.patch_results.pop(0)
            if failure is None:
                return None
            meta = {"api_costs": 0.0, "system_prompt_id": self.prompt.id, **failure}
            return None, meta, False

        async def settle(**kwargs):
            self.settled.append(kwargs)

        runner.async_db = SimpleNamespace(sample_with_fix_mode_async=sample)
        runner._run_patch_async = run_patch
        runner._record_terminal_failed_proposal = settle
        self.runner = runner

    def propose(self) -> None:
        asyncio.run(
            self.runner._generate_evolved_proposal(
                0, "task", "unused", "unused", None, None, None, 0, None, 1
            )
        )

    def stored_prompt(self):
        return self.prompt_db.get(self.prompt.id)


@pytest.mark.parametrize("failure", UNUSABLE_ANSWERS.values(), ids=UNUSABLE_ANSWERS)
def test_unusable_answer_is_a_failed_trial_of_its_prompt(failure):
    proposals = _Proposals([failure])
    proposals.propose()

    stored = proposals.stored_prompt()
    assert stored.program_count == 1
    assert stored.correct_program_count == 0
    assert stored.fitness == 0.0
    assert stored.program_ids == []
    assert stored.program_scores == []
    assert len(proposals.settled) == 1


@pytest.mark.parametrize("failure", OTHER_FAILURES.values(), ids=OTHER_FAILURES)
def test_failure_unrelated_to_the_answer_leaves_the_prompt_alone(failure):
    proposals = _Proposals([failure])
    proposals.propose()

    assert proposals.stored_prompt().program_count == 0


def test_patch_request_without_a_result_leaves_the_prompt_alone():
    proposals = _Proposals([None])
    proposals.propose()

    assert proposals.stored_prompt().program_count == 0


def test_every_failed_resample_is_one_trial():
    """The prompt is sampled for each resample, so each one is a trial of it."""
    proposals = _Proposals([UNUSABLE_ANSWERS["search-not-found"]] * 3)
    proposals.propose()

    assert proposals.stored_prompt().program_count == 3
    assert len(proposals.settled) == 1


def test_failed_trial_lowers_the_fitness_of_a_prompt_with_correct_programs():
    proposals = _Proposals([UNUSABLE_ANSWERS["no-code"]])
    proposals.prompt_db.update_fitness(
        proposals.prompt.id, percentile=0.8, program_id="good", program_score=1.0
    )
    proposals.propose()

    stored = proposals.stored_prompt()
    assert stored.program_count == 2
    assert stored.correct_program_count == 1
    assert stored.fitness == pytest.approx(0.4)
    assert stored.program_ids == ["good"]


@pytest.mark.parametrize("prompt_id", [None, ""], ids=["no-prompt", "empty-id"])
def test_fixed_task_prompt_has_no_trial_to_count(prompt_id: Optional[str]):
    proposals = _Proposals([UNUSABLE_ANSWERS["search-not-found"]])
    proposals.patch_results[0] = {
        **proposals.patch_results[0],
        "system_prompt_id": prompt_id,
    }
    proposals.propose()

    assert proposals.stored_prompt().program_count == 0


def test_prompt_evolution_switched_off_counts_nothing():
    proposals = _Proposals(
        [UNUSABLE_ANSWERS["search-not-found"]], evolve_prompts=False
    )
    proposals.propose()

    assert proposals.stored_prompt().program_count == 0


def test_failing_prompt_loses_its_cold_start_bonus():
    """Issue #251: with epsilon 0 the failing prompt was drawn every time."""
    db = SystemPromptDatabase(SystemPromptConfig(db_path=None))
    working = create_system_prompt("Working")
    failing = create_system_prompt("Failing", parent_id=working.id, generation=1)
    db.add(working)
    db.add(failing)
    for _ in range(db.config.min_programs_for_fitness):
        db.update_fitness(working.id, percentile=0.7)

    runner: Any = object.__new__(ShinkaEvolveRunner)
    runner.evo_config = EvolutionConfig(evolve_prompts=True)
    runner.prompt_db = db
    runner.prompt_percentile_recompute_counter = 0

    async def draw() -> list:
        selections = []
        for _ in range(200):
            selected = db.sample(epsilon=0.0)
            selections.append(selected.id)
            if selected.id == failing.id:
                await runner._record_failed_prompt_trial(
                    {
                        "system_prompt_id": failing.id,
                        **UNUSABLE_ANSWERS["search-not-found"],
                    },
                    "SEARCH text not found in editable regions",
                )
            else:
                db.update_fitness(working.id, percentile=0.7)
        return selections

    selections = asyncio.run(draw())
    assert selections.count(working.id) > selections.count(failing.id)
    assert db.get(failing.id).program_count == selections.count(failing.id)
