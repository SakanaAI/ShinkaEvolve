"""After a reply without content, the retry must send the whole request again."""

import asyncio
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

import pytest

from shinka.core.async_runner import ShinkaEvolveRunner
from shinka.core.sampler import PromptSampler
from shinka.database import Program
from shinka.llm.providers.result import QueryResult

CODE = "# EVOLVE-BLOCK-START\nradius = 0.123\n# EVOLVE-BLOCK-END\n"


class _SilentLLM:
    """Records each request and never answers, like a model that times out."""

    def __init__(self, reply: Optional[QueryResult]) -> None:
        self.reply = reply
        self.requests: List[Dict[str, Any]] = []

    def get_kwargs(self, model_sample_probs: Any = None) -> Dict[str, Any]:
        return {"model_name": "model-a"}

    async def query(
        self, msg: str, system_msg: str, msg_history: Any = (), **_kwargs: Any
    ) -> Optional[QueryResult]:
        self.requests.append(
            {"msg": msg, "system_msg": system_msg, "history": list(msg_history)}
        )
        return self.reply


def _build_runner(llm: _SilentLLM) -> Any:
    runner = object.__new__(ShinkaEvolveRunner)
    runner.llm = llm
    runner.llm_selection = None
    runner.verbose = False
    runner.total_api_cost = 0.0
    runner.results_dir = "results"
    runner.evo_config = SimpleNamespace(max_patch_attempts=3, language="python")
    runner.prompt_sampler = PromptSampler(patch_types=["diff"], patch_type_probs=[1.0])
    runner._get_current_system_prompt = lambda: (None, None)

    async def _save_patch_attempt_async(**_kwargs: Any) -> None:
        return None

    runner._save_patch_attempt_async = _save_patch_attempt_async
    return runner


def _propose_edit(runner: Any) -> None:
    parent = Program(id="parent", code=CODE, combined_score=1.0, correct=True)
    asyncio.run(
        runner._run_patch_async(
            parent_program=parent, archive_programs=[], top_k_programs=[], generation=1
        )
    )


def _propose_fix(runner: Any) -> None:
    broken = Program(id="broken", code=CODE, combined_score=0.0, correct=False)
    asyncio.run(
        runner._run_fix_patch_async(
            incorrect_program=broken, ancestor_inspirations=[], generation=1
        )
    )


def _write_initial_program(runner: Any) -> None:
    with pytest.raises(RuntimeError, match="after 3 attempts"):
        asyncio.run(runner._generate_initial_program())


@pytest.mark.parametrize("empty_result", [False, True])
@pytest.mark.parametrize(
    "ask, needed",
    [
        (_propose_edit, CODE),
        (_propose_fix, CODE),
        (_write_initial_program, "written in python"),
    ],
)
def test_retry_after_an_empty_reply_keeps_the_request(ask, needed, empty_result):
    reply = None
    if empty_result:
        reply = QueryResult(
            content=None,
            msg="",
            system_msg="",
            new_msg_history=[],
            model_name="model-a",
            kwargs={},
            input_tokens=1,
            output_tokens=1,
        )
    llm = _SilentLLM(reply)

    ask(_build_runner(llm))

    first, *retries = llm.requests
    assert needed in first["msg"]
    assert retries == [first, first]
