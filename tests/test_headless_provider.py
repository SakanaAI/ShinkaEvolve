from __future__ import annotations

import json
import shlex
import stat
import sys
import asyncio
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from shinka.cli import run as cli_run
from shinka.edit import apply_diff_patch
from shinka.llm.client import get_async_client_llm, get_client_llm
from shinka.llm.kwargs import sample_model_kwargs
from shinka.llm.providers import headless
from shinka.llm.providers.errors import EmptyResponseError
from shinka.llm.providers.headless import (
    parse_headless_model,
    query_headless,
    query_headless_async,
)
from shinka.llm.providers.model_resolver import resolve_model_backend
from shinka.model_availability import validate_model_env_access


def _make_fake_headless(tmp_path: Path) -> Path:
    script = tmp_path / "fake_headless.py"
    script.write_text(
        "\n".join(
            [
                "from __future__ import annotations",
                "import json",
                "import sys",
                "from pathlib import Path",
                "",
                "if '--check' in sys.argv:",
                "    raise SystemExit(0)",
                "",
                "prompt_path = Path(sys.argv[sys.argv.index('--prompt-file') + 1])",
                "work_dir = Path(sys.argv[sys.argv.index('--work-dir') + 1])",
                "assert prompt_path.exists(), prompt_path",
                "assert work_dir.exists(), work_dir",
                "print('<NAME>')",
                "print('raise_score')",
                "print('</NAME>')",
                "print('<DESCRIPTION>')",
                "print('Deterministic fake headless mutation.')",
                "print('</DESCRIPTION>')",
                "print('<CODE>')",
                "print('```python')",
                "print('# EVOLVE-BLOCK-START')",
                "print('def score():')",
                "print('    return 1.0')",
                "print('# EVOLVE-BLOCK-END')",
                "print('```')",
                "print('</CODE>')",
                "print(json.dumps({'usage': {'input_tokens': 11, 'output_tokens': 13, 'thinking_tokens': 0, 'cost': 0.0}}))",
            ]
        ),
        encoding="utf-8",
    )
    script.chmod(script.stat().st_mode | stat.S_IXUSR)
    return script


def _fake_headless_command(script: Path) -> str:
    return f"{shlex.quote(sys.executable)} {shlex.quote(str(script))}"


def _make_task_dir(tmp_path: Path) -> Path:
    task_dir = tmp_path / "headless_task"
    task_dir.mkdir()
    (task_dir / "initial.py").write_text(
        "\n".join(
            [
                "# EVOLVE-BLOCK-START",
                "def score():",
                "    return 0.0",
                "# EVOLVE-BLOCK-END",
                "",
            ]
        ),
        encoding="utf-8",
    )
    (task_dir / "evaluate.py").write_text(
        "\n".join(
            [
                "from __future__ import annotations",
                "",
                "import argparse",
                "import importlib.util",
                "import json",
                "from pathlib import Path",
                "",
                "def _load(path):",
                "    spec = importlib.util.spec_from_file_location('program', path)",
                "    module = importlib.util.module_from_spec(spec)",
                "    spec.loader.exec_module(module)",
                "    return module",
                "",
                "def main(program_path: str, results_dir: str):",
                "    score = float(_load(program_path).score())",
                "    Path(results_dir).mkdir(parents=True, exist_ok=True)",
                "    Path(results_dir, 'metrics.json').write_text(json.dumps({'combined_score': score, 'public': {'score': score}, 'private': {}}))",
                "    Path(results_dir, 'correct.json').write_text(json.dumps({'correct': True, 'error': ''}))",
                "",
                "if __name__ == '__main__':",
                "    parser = argparse.ArgumentParser()",
                "    parser.add_argument('--program_path', required=True)",
                "    parser.add_argument('--results_dir', required=True)",
                "    args = parser.parse_args()",
                "    main(args.program_path, args.results_dir)",
                "",
            ]
        ),
        encoding="utf-8",
    )
    return task_dir


def test_parse_headless_model_with_model_and_effort():
    parsed = parse_headless_model("headless/opencode@openai/gpt-5.4?effort=high")

    assert parsed.agent == "opencode"
    assert parsed.agent_model == "openai/gpt-5.4"
    assert parsed.effort == "high"


def test_resolve_headless_model_backend():
    resolved = resolve_model_backend("headless/codex@gpt-5.5?effort=high")

    assert resolved.provider == "headless"
    assert resolved.api_model_name == "headless/codex@gpt-5.5?effort=high"
    assert resolved.base_url is None


def test_get_client_allows_headless_without_api_client():
    client, model_name, provider = get_client_llm("headless/codex")
    async_client, async_model_name, async_provider = get_async_client_llm(
        "headless/codex"
    )

    assert client is None
    assert model_name == "headless/codex"
    assert provider == "headless"
    assert async_client is None
    assert async_model_name == "headless/codex"
    assert async_provider == "headless"


def test_headless_kwargs_skip_api_only_parameters():
    kwargs = sample_model_kwargs(
        model_names=["headless/codex@gpt-5.5?effort=high"],
        temperatures=[0.0, 1.0],
        max_tokens=[128],
        reasoning_efforts=["high"],
    )

    assert kwargs == {"model_name": "headless/codex@gpt-5.5?effort=high"}


def test_query_headless_invokes_command_and_parses_usage(tmp_path, monkeypatch):
    fake_headless = _make_fake_headless(tmp_path)
    monkeypatch.setenv("SHINKA_HEADLESS_COMMAND", _fake_headless_command(fake_headless))
    monkeypatch.setenv("SHINKA_HEADLESS_TIMEOUT", "10")
    work_dir = tmp_path / "work"
    work_dir.mkdir()

    result = query_headless(
        None,
        "headless/codex@test-model?effort=low",
        "user request",
        "system instructions",
        [],
        output_model=None,
        headless_work_dir=str(work_dir),
    )

    assert "raise_score" in result.content
    assert result.model_name == "headless/codex@test-model?effort=low"
    assert result.input_tokens == 11
    assert result.output_tokens == 13
    assert Path(result.kwargs["headless_prompt_path"]).exists()


def test_query_headless_invokes_claude_through_shell(tmp_path, monkeypatch):
    fake_headless = _make_fake_headless(tmp_path)
    monkeypatch.setenv("SHINKA_HEADLESS_COMMAND", _fake_headless_command(fake_headless))
    monkeypatch.setenv("SHINKA_HEADLESS_TIMEOUT", "10")

    result = query_headless(
        None,
        "headless/claude",
        "user request",
        "system instructions",
        [],
        output_model=None,
        headless_work_dir=str(tmp_path),
    )

    assert "raise_score" in result.content
    assert result.model_name == "headless/claude"


def test_query_headless_accepts_nested_cost_usage(tmp_path, monkeypatch):
    script = tmp_path / "nested_cost_headless.py"
    script.write_text(
        "\n".join(
            [
                "import json",
                "import sys",
                "from pathlib import Path",
                "if '--check' in sys.argv:",
                "    raise SystemExit(0)",
                "Path(sys.argv[sys.argv.index('--prompt-file') + 1]).exists() or sys.exit(2)",
                "print('content')",
                "print(json.dumps({'usage': {'inputTokens': 1, 'outputTokens': 2, 'reasoningOutputTokens': 3, 'cost': {'input': 0.01, 'output': 0.02, 'total': 0.03}}}))",
            ]
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("SHINKA_HEADLESS_COMMAND", _fake_headless_command(script))

    result = query_headless(
        None,
        "headless/codex",
        "user request",
        "system instructions",
        [],
        output_model=None,
        headless_work_dir=str(tmp_path),
    )

    assert result.cost == pytest.approx(0.03)
    assert result.input_cost == pytest.approx(0.01)
    assert result.output_cost == pytest.approx(0.02)
    assert result.input_tokens == 1
    assert result.output_tokens == 2
    assert result.thinking_tokens == 3


@pytest.mark.parametrize("use_async", [False, True])
def test_query_headless_keeps_blank_lines_in_the_reply(
    tmp_path, monkeypatch, use_async
):
    original = "def helper():\n    return 0.0\n\ndef score():\n    return helper()\n"
    reply = (
        "<DIFF>\n<<<<<<< SEARCH\n"
        f"{original}"
        "=======\n"
        f"{original.replace('0.0', '1.0')}"
        ">>>>>>> REPLACE\n</DIFF>"
    )
    script = tmp_path / "blank_lines_headless.py"
    script.write_text(
        f"print({reply!r})\n"
        "print()\n"
        """print('{"usage": {"input_tokens": 1, "output_tokens": 1}}')\n"""
        "print()\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("SHINKA_HEADLESS_COMMAND", _fake_headless_command(script))
    query_args = (None, "headless/codex", "user request", "system instructions", [])
    query_kwargs = {"output_model": None, "headless_work_dir": str(tmp_path)}

    if use_async:
        result = asyncio.run(query_headless_async(*query_args, **query_kwargs))
    else:
        result = query_headless(*query_args, **query_kwargs)

    assert result.content == reply
    updated, num_applied, _, error, _, _ = apply_diff_patch(
        patch_str=result.content,
        original_str=f"# EVOLVE-BLOCK-START\n{original}# EVOLVE-BLOCK-END\n",
        language="python",
        verbose=False,
    )
    assert error is None
    assert num_applied == 1
    assert "return 1.0" in updated


def test_headless_usage_only_result_retains_charge(tmp_path, monkeypatch):
    async def complete(**kwargs):
        return SimpleNamespace(
            returncode=0,
            stdout='{"usage":{"inputTokens":11,"cost":{"total":0.6}}}\n',
        )

    monkeypatch.setattr(headless, "_run_headless_command_async", complete)
    with pytest.raises(EmptyResponseError) as caught:
        asyncio.run(
            query_headless_async(
                None, "headless/codex", "msg", "sys", [], None,
                headless_work_dir=str(tmp_path),
            )
        )
    assert caught.value.cost == pytest.approx(0.6)
    assert caught.value.cost_results["input_tokens"] == 11


def test_query_headless_serializes_claude_async_calls(tmp_path, monkeypatch):
    active = 0
    max_active = 0

    class FakeProcess:
        returncode = 0

        async def communicate(self):
            nonlocal active
            await asyncio.sleep(0.01)
            active -= 1
            return (
                b"content\n"
                b'{"usage":{"inputTokens":1,"outputTokens":1,"cost":{"total":0}}}',
                b"",
            )

        def kill(self):
            raise AssertionError("fake process should not time out")

    async def fake_create_subprocess_shell(*args, **kwargs):
        nonlocal active, max_active
        active += 1
        max_active = max(max_active, active)
        return FakeProcess()

    monkeypatch.setenv("SHINKA_HEADLESS_COMMAND", "headless")
    monkeypatch.setattr(
        asyncio,
        "create_subprocess_shell",
        fake_create_subprocess_shell,
    )

    async def run_queries():
        await asyncio.gather(
            query_headless_async(
                None,
                "headless/claude",
                "user request",
                "system instructions",
                [],
                output_model=None,
                headless_work_dir=str(tmp_path),
            ),
            query_headless_async(
                None,
                "headless/claude",
                "user request",
                "system instructions",
                [],
                output_model=None,
                headless_work_dir=str(tmp_path),
            ),
        )

    asyncio.run(run_queries())

    assert max_active == 1


def test_validate_model_env_access_runs_headless_check(tmp_path, monkeypatch):
    fake_headless = _make_fake_headless(tmp_path)
    monkeypatch.setenv("SHINKA_HEADLESS_COMMAND", _fake_headless_command(fake_headless))
    monkeypatch.setenv("SHINKA_HEADLESS_TIMEOUT", "10")

    validate_model_env_access(llm_models=["headless/codex"])


@pytest.mark.integration
def test_shinka_run_full_headless_cli_mutation_succeeds(tmp_path, monkeypatch):
    fake_headless = _make_fake_headless(tmp_path)
    task_dir = _make_task_dir(tmp_path)
    results_dir = tmp_path / "results"
    monkeypatch.setenv("SHINKA_HEADLESS_COMMAND", _fake_headless_command(fake_headless))
    monkeypatch.setenv("SHINKA_HEADLESS_TIMEOUT", "10")

    exit_code = cli_run.main(
        [
            "--task-dir",
            str(task_dir),
            "--results_dir",
            str(results_dir),
            "--num_generations",
            "2",
            "--max-evaluation-jobs",
            "1",
            "--max-proposal-jobs",
            "1",
            "--max-db-workers",
            "1",
            "--no-verbose",
            "--set",
            'evo.llm_models=["headless/codex@test-model?effort=low"]',
            "--set",
            "evo.llm_dynamic_selection=null",
            "--set",
            "evo.embedding_model=null",
            "--set",
            'evo.patch_types=["full"]',
            "--set",
            "evo.patch_type_probs=[1.0]",
            "--set",
            "evo.max_patch_resamples=1",
            "--set",
            "evo.max_novelty_attempts=1",
            "--set",
            "evo.max_patch_attempts=1",
            "--set",
            "db.num_islands=1",
            "--set",
            "db.archive_size=4",
        ]
    )

    assert exit_code == 0
    attempt_prompts = list(results_dir.glob("gen_1/attempts/**/headless_prompt.md"))
    assert attempt_prompts, sorted(str(path) for path in results_dir.rglob("*"))
    assert "Current program" in attempt_prompts[0].read_text(encoding="utf-8")

    metrics_files = list(results_dir.glob("gen_1/**/metrics.json"))
    assert metrics_files
    best_score = max(
        json.loads(path.read_text(encoding="utf-8"))["combined_score"]
        for path in metrics_files
    )
    assert best_score == pytest.approx(1.0)


def _let_parked_waiters_through(lock: threading.Lock, waiters: int) -> None:
    """Hand the lock to every thread still parked on it, so the loop can close."""
    for _ in range(waiters + 1):
        if lock.locked():
            lock.release()
        time.sleep(0.02)


def test_cancelled_waiters_leave_the_cli_lock_to_the_next_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Ctrl-C, SIGTERM and SIGHUP cancel every proposal. One that waited for
    # the CLI lock must not take it afterwards: nobody would release it, the
    # other waiters would block for good, and the event loop could not close.
    lock = threading.Lock()
    monkeypatch.setattr(headless, "_THREAD_LOCK", lock)

    async def run() -> tuple[bool, set[str]]:
        lock.acquire()  # A CLI call in flight.
        waiters = [
            asyncio.ensure_future(headless._acquire_cli_lock_async()) for _ in range(3)
        ]
        try:
            await asyncio.sleep(0.1)
            for waiter in waiters:
                waiter.cancel()
            await asyncio.gather(*waiters, return_exceptions=True)
            lock.release()  # The call in flight returns.
            await asyncio.sleep(0.2)

            free = lock.acquire(blocking=False)
            still_waiting = {
                thread.name
                for thread in threading.enumerate()
                if thread.name.startswith("asyncio_")
            }
            return free, still_waiting
        finally:
            _let_parked_waiters_through(lock, len(waiters))

    free, still_waiting = asyncio.run(asyncio.wait_for(run(), timeout=10.0))

    assert free
    assert still_waiting == set()


def test_calls_that_wait_for_the_cli_lock_leave_the_thread_pool_free(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The loop's default pool has few threads: cores + 4. A waiter that parks
    # one for as long as a CLI call takes stalls everything else that uses it.
    lock = threading.Lock()
    monkeypatch.setattr(headless, "_THREAD_LOCK", lock)

    async def run() -> bool:
        loop = asyncio.get_running_loop()
        lock.acquire()  # A CLI call in flight.
        waiters = [
            asyncio.ensure_future(headless._acquire_cli_lock_async()) for _ in range(40)
        ]
        try:
            await asyncio.sleep(0.1)
            pool_job = loop.run_in_executor(None, lambda: None)
            done, _ = await asyncio.wait([pool_job], timeout=2.0)
            return bool(done)
        finally:
            for waiter in waiters:
                waiter.cancel()
            _let_parked_waiters_through(lock, len(waiters))

    assert asyncio.run(run())


def test_waiter_gets_the_cli_lock_once_it_is_free(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lock = threading.Lock()
    monkeypatch.setattr(headless, "_THREAD_LOCK", lock)

    async def run() -> bool:
        lock.acquire()
        waiter = asyncio.ensure_future(headless._acquire_cli_lock_async())
        await asyncio.sleep(0.1)
        assert not waiter.done()
        lock.release()
        await asyncio.wait_for(waiter, timeout=5.0)
        return lock.locked()

    assert asyncio.run(run())
