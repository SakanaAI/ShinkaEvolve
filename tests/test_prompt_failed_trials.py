"""An answered patch request that gives no program is a failed trial of its prompt."""

import asyncio
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Optional, Tuple

import pytest

import shinka.core.async_runner as async_runner_module
from shinka.core import EvolutionConfig
from shinka.core.async_runner import ShinkaEvolveRunner
from shinka.core.config import FOLDER_PREFIX
from shinka.database import DatabaseConfig, Program
from shinka.database.prompt_dbase import (
    SystemPromptConfig,
    SystemPromptDatabase,
    create_system_prompt,
)
from shinka.llm import QueryResult
from shinka.llm.providers.errors import LLMEndpointError

MODEL = "gpt-5-mini"
Reply = Callable[[], Optional[QueryResult]]

PATCH_ERRORS = {
    "search-not-found": "SEARCH text not found in editable regions",
    "no-changes": None,  # the runner reports "No changes applied"
    "no-code": "Could not extract code from patch string",
    "unlisted-message": "A message no classifier knows",
}

ONE_REGION = (
    "import math\n\n"
    "# EVOLVE-BLOCK-START\ndef f(x):\n    return x + 1\n# EVOLVE-BLOCK-END\n\n"
    "def run():\n    return f(1)\n"
)
TWO_REGIONS = (
    ONE_REGION + "\n# EVOLVE-BLOCK-START\ndef g(x):\n    return x\n# EVOLVE-BLOCK-END\n"
)
NO_REGION = "def f(x):\n    return x + 1\n"


def _search_replace(search: str, replace: str) -> str:
    return f"<<<<<<< SEARCH\n{search}\n=======\n{replace}\n>>>>>>> REPLACE"


FULL_REWRITE_WITHOUT_MARKERS = "```python\ndef f(x):\n    return x + 5\n```"

# Answers the real patch functions turn down: (patch type, parent, answer).
REJECTED_ANSWERS = {
    "diff-search-text-absent": (
        "diff",
        ONE_REGION,
        _search_replace("    return x + 9", "    return x + 3"),
    ),
    "diff-no-blocks": ("diff", ONE_REGION, "I would make f faster."),
    "diff-search-is-only-a-marker": (
        "diff",
        ONE_REGION,
        _search_replace("# EVOLVE-BLOCK-START", "# EVOLVE-BLOCK-START\nimport os"),
    ),
    "full-no-code": ("full", ONE_REGION, "I would make f faster."),
    "full-two-regions-no-markers": ("full", TWO_REGIONS, FULL_REWRITE_WITHOUT_MARKERS),
}

# The same kind of answer for a parent no patch can change.
PARENT_WITHOUT_REGION = {
    "diff": (
        "diff",
        NO_REGION,
        _search_replace("    return x + 1", "    return x + 2"),
    ),
    "full": ("full", NO_REGION, FULL_REWRITE_WITHOUT_MARKERS),
}


def _answer(content: Optional[str] = "<NAME>n</NAME> not a patch") -> QueryResult:
    return QueryResult(
        content=content,
        msg="request",
        system_msg="system",
        new_msg_history=[],
        model_name=MODEL,
        kwargs={},
        input_tokens=1,
        output_tokens=1,
        cost=0.0,
    )


def _output_limit() -> QueryResult:
    reply = _answer(content=None)
    reply.incomplete_reason = "max_output_tokens"
    return reply


def _no_answer() -> None:
    return None  # every retry of the request failed


def _raise(error: BaseException) -> Reply:
    def reply() -> Optional[QueryResult]:
        raise error

    return reply


class _ScriptedLLM:
    """Answers the n-th query with the n-th reply, then repeats the last one."""

    model_names = [MODEL]
    model_sample_probs = None

    def __init__(self, replies: List[Reply]) -> None:
        self.replies = list(replies)

    def get_kwargs(
        self, model_sample_probs: Optional[List[float]] = None
    ) -> Dict[str, Any]:
        return {"model_name": MODEL, "temperature": 0.0}

    async def query(self, **_kwargs: Any) -> Optional[QueryResult]:
        reply = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        return reply()


class _Proposals:
    """A runner reduced to proposal generation, with a scripted model.

    The patch step is a stand-in that turns every answer down with
    patch_error, unless real_patch_type is given: then the real patch
    functions judge the answers.
    """

    def __init__(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Any,
        replies: List[Reply],
        *,
        patch_error: Optional[str] = PATCH_ERRORS["search-not-found"],
        real_patch_type: Optional[str] = None,
        parent_code: str = ONE_REGION,
        resamples: int = 1,
        patch_attempts: int = 1,
    ) -> None:
        self.settled: List[dict] = []
        self.prompt_db = SystemPromptDatabase(SystemPromptConfig(db_path=None))
        self.prompt = create_system_prompt("Evolved prompt")
        self.prompt_db.add(self.prompt)
        self.sampled_prompt_id: Optional[str] = self.prompt.id

        runner: Any = object.__new__(ShinkaEvolveRunner)
        runner.evo_config = EvolutionConfig(
            evolve_prompts=True,
            max_novelty_attempts=1,
            max_patch_resamples=resamples,
            max_patch_attempts=patch_attempts,
        )
        runner.db_config = DatabaseConfig()
        runner.llm_selection = None
        runner.llm = _ScriptedLLM(replies)
        runner.verbose = False
        runner.total_api_cost = 0.0
        runner.results_dir = str(tmp_path)
        runner.lang_ext = "py"
        runner.slot_available = asyncio.Event()
        runner.prompt_db = self.prompt_db
        runner.prompt_percentile_recompute_counter = 0
        patch_type = real_patch_type or "diff"
        runner.prompt_sampler = SimpleNamespace(
            task_sys_msg="task",
            sample=lambda **_kwargs: ("system", "patch request", patch_type),
        )
        runner._get_current_system_prompt = lambda: ("task", self.sampled_prompt_id)
        parent = Program(id="parent", code=parent_code, generation=0, correct=True)

        async def sample(**_kwargs: Any) -> Tuple[Any, ...]:
            return parent, [], [], False

        async def save_attempt(**_kwargs: Any) -> None:
            return None

        async def settle(**kwargs: Any) -> None:
            self.settled.append(kwargs)

        async def patch_does_not_apply(**_kwargs: Any) -> Tuple[Any, ...]:
            return parent_code, 0, None, patch_error, None, None

        runner.async_db = SimpleNamespace(sample_with_fix_mode_async=sample)
        runner._save_patch_attempt_async = save_attempt
        runner._record_terminal_failed_proposal = settle
        if real_patch_type is None:
            monkeypatch.setattr(
                async_runner_module, "apply_patch_async", patch_does_not_apply
            )
        self.runner = runner

    def propose(self) -> None:
        asyncio.run(
            self.runner._generate_evolved_proposal(
                0, "task", "unused", "unused", None, None, None, 0, None, 1
            )
        )

    def stored_prompt(self):
        return self.prompt_db.get(self.prompt.id)


@pytest.mark.parametrize("patch_error", PATCH_ERRORS.values(), ids=PATCH_ERRORS)
def test_unusable_answer_is_a_failed_trial_of_its_prompt(
    monkeypatch, tmp_path, patch_error
):
    proposals = _Proposals(monkeypatch, tmp_path, [_answer], patch_error=patch_error)
    proposals.propose()

    stored = proposals.stored_prompt()
    assert stored.program_count == 1
    assert stored.correct_program_count == 0
    assert stored.fitness == 0.0
    assert stored.program_ids == []
    assert stored.program_scores == []
    assert len(proposals.settled) == 1
    assert proposals.settled[0]["meta_patch_data"]["answer_rejected"] is True


@pytest.mark.parametrize("case", REJECTED_ANSWERS)
def test_answer_the_patch_functions_turn_down_is_a_failed_trial(
    monkeypatch, tmp_path, case
):
    """Whatever the message: the real patch functions decide, not its wording."""
    patch_type, parent_code, answer = REJECTED_ANSWERS[case]
    proposals = _Proposals(
        monkeypatch,
        tmp_path,
        [lambda: _answer(answer)],
        real_patch_type=patch_type,
        parent_code=parent_code,
        resamples=2,
    )
    proposals.propose()

    stored = proposals.stored_prompt()
    assert stored.program_count == 2
    assert stored.correct_program_count == 0
    assert proposals.settled[0]["meta_patch_data"]["answer_rejected"] is True


@pytest.mark.parametrize("case", PARENT_WITHOUT_REGION)
def test_parent_without_an_editable_region_leaves_the_prompt_alone(
    monkeypatch, tmp_path, case
):
    """No answer could have changed such a parent, so none is blamed."""
    patch_type, parent_code, answer = PARENT_WITHOUT_REGION[case]
    proposals = _Proposals(
        monkeypatch,
        tmp_path,
        [lambda: _answer(answer)],
        real_patch_type=patch_type,
        parent_code=parent_code,
    )
    proposals.propose()

    assert len(proposals.settled) == 1
    assert proposals.stored_prompt().program_count == 0
    assert proposals.settled[0]["meta_patch_data"]["answer_rejected"] is False


def test_patch_step_that_fails_on_its_own_leaves_the_prompt_alone(
    monkeypatch, tmp_path
):
    """The patch files cannot be written: no verdict on the answer."""
    patch_type, parent_code, answer = REJECTED_ANSWERS["diff-search-text-absent"]
    (tmp_path / f"{FOLDER_PREFIX}_0").write_text("a file where the folder belongs")
    proposals = _Proposals(
        monkeypatch,
        tmp_path,
        [lambda: _answer(answer)],
        real_patch_type=patch_type,
        parent_code=parent_code,
    )
    proposals.propose()

    assert len(proposals.settled) == 1
    assert proposals.stored_prompt().program_count == 0
    assert proposals.settled[0]["meta_patch_data"]["answer_rejected"] is False


@pytest.mark.parametrize(
    "reply",
    [
        _no_answer,
        lambda: _answer(content=None),
        _output_limit,
        _raise(LLMEndpointError(401, "invalid_api_key")),
        _raise(ConnectionError("Connection reset by peer")),
    ],
    ids=["no-reply", "empty-reply", "output-limit", "endpoint-error", "exception"],
)
def test_request_without_an_answer_leaves_the_prompt_alone(
    monkeypatch, tmp_path, reply
):
    """An outage or a rate limit says nothing about the prompt."""
    proposals = _Proposals(monkeypatch, tmp_path, [reply], resamples=2)
    proposals.propose()

    assert proposals.stored_prompt().program_count == 0


def test_every_failed_resample_is_one_trial(monkeypatch, tmp_path):
    """The prompt is sampled for each resample, so each one is a trial of it."""
    proposals = _Proposals(monkeypatch, tmp_path, [_answer], resamples=3)
    proposals.propose()

    assert proposals.stored_prompt().program_count == 3
    assert len(proposals.settled) == 1


def test_retries_within_one_request_are_one_trial(monkeypatch, tmp_path):
    proposals = _Proposals(monkeypatch, tmp_path, [_answer], patch_attempts=3)
    proposals.propose()

    assert proposals.stored_prompt().program_count == 1


@pytest.mark.parametrize(
    "later_reply", [_no_answer, _output_limit], ids=["silence", "output-limit"]
)
def test_rejected_answer_is_a_failed_trial_whatever_the_retry_brings(
    monkeypatch, tmp_path, later_reply
):
    proposals = _Proposals(
        monkeypatch, tmp_path, [_answer, later_reply], patch_attempts=2
    )
    proposals.propose()

    assert proposals.stored_prompt().program_count == 1


def test_failed_trial_lowers_the_fitness_of_a_prompt_with_correct_programs(
    monkeypatch, tmp_path
):
    proposals = _Proposals(monkeypatch, tmp_path, [_answer])
    proposals.prompt_db.update_fitness(
        proposals.prompt.id, percentile=0.8, program_id="good", program_score=1.0
    )
    proposals.propose()

    stored = proposals.stored_prompt()
    assert stored.program_count == 2
    assert stored.correct_program_count == 1
    assert stored.fitness == pytest.approx(0.4)
    assert stored.program_ids == ["good"]


def test_fixed_task_prompt_has_no_trial_to_count(monkeypatch, tmp_path):
    proposals = _Proposals(monkeypatch, tmp_path, [_answer])
    proposals.sampled_prompt_id = None
    proposals.propose()

    assert proposals.stored_prompt().program_count == 0


def test_prompt_evolution_switched_off_counts_nothing(monkeypatch, tmp_path):
    proposals = _Proposals(monkeypatch, tmp_path, [_answer])
    proposals.runner.evo_config.evolve_prompts = False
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
    failure = {"system_prompt_id": failing.id, "answer_rejected": True}

    async def draw() -> list:
        selections = []
        for _ in range(200):
            selected = db.sample(epsilon=0.0)
            selections.append(selected.id)
            if selected.id == failing.id:
                await runner._record_failed_prompt_trial(failure)
            else:
                db.update_fitness(working.id, percentile=0.7)
        return selections

    selections = asyncio.run(draw())
    assert selections.count(working.id) > selections.count(failing.id)
    assert db.get(failing.id).program_count == selections.count(failing.id)
