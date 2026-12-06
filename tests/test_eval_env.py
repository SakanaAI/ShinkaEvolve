"""Local evaluation processes start without the launcher's provider credentials."""

import json
import os
from pathlib import Path
from typing import Any, Dict, List

import pytest

from shinka.env import SKIP_DOTENV_ENV, load_shinka_dotenv
from shinka.launch import JobScheduler, LocalJobConfig
from shinka.launch.eval_env import evaluation_env, is_provider_credential

CREDENTIALS = [
    "OPENAI_API_KEY",
    "ANTHROPIC_API_KEY",
    "ANTHROPIC_AUTH_TOKEN",
    "CLAUDE_CODE_OAUTH_TOKEN",
    "GEMINI_API_KEY",
    "DEEPSEEK_API_KEY",
    "OPENROUTER_API_KEY",
    "AZURE_OPENAI_API_KEY",
    "LOCAL_OPENAI_API_KEY",
    "CUSTOM_API_KEY",
    "AWS_ACCESS_KEY_ID",
    "AWS_SECRET_ACCESS_KEY",
    "AWS_SESSION_TOKEN",
    "AWS_BEARER_TOKEN_BEDROCK",
    "OPENAI_ADMIN_KEY",
    "OPENAI_WEBHOOK_SECRET",
    "OPENAI_CUSTOM_HEADERS",
    "ANTHROPIC_CUSTOM_HEADERS",
    "ANTHROPIC_WEBHOOK_SIGNING_KEY",
]
SETTINGS = [
    "PATH",
    "HOME",
    "OPENAI_BASE_URL",
    "OPENAI_ORG_ID",
    "ANTHROPIC_BASE_URL",
    "AWS_REGION",
    "AWS_REGION_NAME",
    "AZURE_API_ENDPOINT",
    "AZURE_API_VERSION",
    "GOOGLE_CLOUD_PROJECT",
    "CUDA_VISIBLE_DEVICES",
    "SHINKA_EVAL_VERBOSE",
    "API_KEY_HELP_URL",
]

EVALUATOR = """
import json
import os
import sys
from pathlib import Path

import shinka  # an evaluator imports shinka, which loads dotenv files

results = Path(sys.argv[sys.argv.index("--results_dir") + 1])
results.mkdir(parents=True, exist_ok=True)
(results / "env.json").write_text(json.dumps(dict(os.environ)))
(results / "correct.json").write_text(json.dumps({"correct": True, "error": None}))
(results / "metrics.json").write_text(json.dumps({"combined_score": 1.0}))
"""


@pytest.mark.parametrize("name", CREDENTIALS)
def test_provider_credential_is_recognized(name: str) -> None:
    assert is_provider_credential(name)
    assert is_provider_credential(name.lower())


@pytest.mark.parametrize("name", SETTINGS)
def test_setting_is_not_a_credential(name: str) -> None:
    assert not is_provider_credential(name)


def test_evaluation_env_drops_credentials_and_keeps_the_rest() -> None:
    launcher_env = {name: "secret" for name in CREDENTIALS}
    launcher_env.update({name: "plain" for name in SETTINGS})

    env = evaluation_env(launcher_env, [])

    assert not set(CREDENTIALS) & set(env)
    assert {name: env[name] for name in SETTINGS} == {name: "plain" for name in SETTINGS}
    assert env[SKIP_DOTENV_ENV] == "1"
    assert set(CREDENTIALS) <= set(launcher_env)  # the launcher's own is untouched


def test_evaluation_env_keeps_the_credentials_passed_through() -> None:
    launcher_env = {name: "secret" for name in CREDENTIALS}

    env = evaluation_env(launcher_env, ["OPENAI_API_KEY", "AWS_SECRET_ACCESS_KEY"])

    kept = {name for name in env if name != SKIP_DOTENV_ENV}
    assert kept == {"OPENAI_API_KEY", "AWS_SECRET_ACCESS_KEY"}


def test_passthrough_of_an_unset_variable_adds_nothing() -> None:
    assert evaluation_env({"PATH": "/bin"}, ["OPENAI_API_KEY"]) == {
        "PATH": "/bin",
        SKIP_DOTENV_ENV: "1",
    }


@pytest.mark.parametrize("flag, loaded", [("1", False), ("0", True), (None, True)])
def test_dotenv_files_are_skipped_only_on_request(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, flag: Any, loaded: bool
) -> None:
    (tmp_path / ".env").write_text("SHINKA_TEST_DOTENV_KEY=from-dotenv\n")
    monkeypatch.delenv("SHINKA_TEST_DOTENV_KEY", raising=False)
    if flag is None:
        monkeypatch.delenv(SKIP_DOTENV_ENV, raising=False)
    else:
        monkeypatch.setenv(SKIP_DOTENV_ENV, flag)

    paths = load_shinka_dotenv(package_root=tmp_path / "none", cwd=tmp_path)

    assert bool(paths) is loaded
    try:
        assert (os.environ.get("SHINKA_TEST_DOTENV_KEY") == "from-dotenv") is loaded
    finally:
        monkeypatch.delenv("SHINKA_TEST_DOTENV_KEY", raising=False)


def test_passthrough_accepts_any_sequence_of_names() -> None:
    config = LocalJobConfig(eval_env_passthrough=(" OPENAI_API_KEY ", "CUSTOM_API_KEY"))
    assert config.eval_env_passthrough == ["OPENAI_API_KEY", "CUSTOM_API_KEY"]
    assert LocalJobConfig().eval_env_passthrough == []


@pytest.mark.parametrize(
    "value", ["OPENAI_API_KEY", ["OPENAI_API_KEY", ""], ["OPENAI_API_KEY", 3]]
)
def test_passthrough_rejects_what_is_not_a_list_of_names(value: Any) -> None:
    with pytest.raises(ValueError, match="eval_env_passthrough"):
        LocalJobConfig(eval_env_passthrough=value)


def _evaluation_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, passthrough: List[str]
) -> Dict[str, str]:
    """What a real local evaluation process finds in os.environ."""
    evaluator = tmp_path / "evaluate.py"
    evaluator.write_text(EVALUATOR)
    program = tmp_path / "gen_0" / "main.py"
    program.parent.mkdir()
    program.write_text("x = 1\n")
    results_dir = program.parent / "results"
    # The launch directory holds a dotenv file with a key, as in a normal setup.
    (tmp_path / ".env").write_text("ANTHROPIC_API_KEY=from-dotenv\n")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OPENAI_API_KEY", "from-launcher")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "from-launcher")
    monkeypatch.setenv("CUSTOM_API_KEY", "from-launcher")
    monkeypatch.setenv("SHINKA_TEST_SETTING", "from-launcher")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)

    scheduler = JobScheduler(
        "local",
        LocalJobConfig(
            eval_program_path=str(evaluator), eval_env_passthrough=passthrough
        ),
    )
    try:
        scheduler.run(str(program), str(results_dir))
    finally:
        scheduler.shutdown()
    return json.loads((results_dir / "env.json").read_text())


def test_local_evaluation_process_does_not_see_provider_credentials(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env = _evaluation_environment(tmp_path, monkeypatch, [])

    assert "OPENAI_API_KEY" not in env
    assert "AWS_SECRET_ACCESS_KEY" not in env
    assert "CUSTOM_API_KEY" not in env
    assert "ANTHROPIC_API_KEY" not in env  # importing shinka did not reload .env
    assert env["SHINKA_TEST_SETTING"] == "from-launcher"
    assert env["PYTHONUNBUFFERED"] == "1"


def test_local_evaluation_process_keeps_the_credentials_passed_through(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env = _evaluation_environment(tmp_path, monkeypatch, ["OPENAI_API_KEY"])

    assert env["OPENAI_API_KEY"] == "from-launcher"
    assert "AWS_SECRET_ACCESS_KEY" not in env
    assert "ANTHROPIC_API_KEY" not in env
