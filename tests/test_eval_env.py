"""Local evaluation processes start without the launcher's provider credentials."""

import json
import logging
import os
from pathlib import Path
from typing import Any, Dict, List

import pytest

from hydra import compose, initialize_config_dir
from hydra.utils import instantiate

import shinka.launch.eval_env as eval_env_module
import shinka.launch.scheduler as scheduler_module
from shinka.configs import config_root
from shinka.env import SKIP_DOTENV_ENV, load_shinka_dotenv
from shinka.launch import JobScheduler, LocalJobConfig
from shinka.launch.eval_env import (
    evaluation_env,
    is_provider_credential,
    unset_passthrough,
    withheld_variables,
)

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
    "value",
    [
        "OPENAI_API_KEY",
        ["OPENAI_API_KEY", ""],
        ["OPENAI_API_KEY", 3],
        {"OPENAI_API_KEY": "sk-value-that-must-not-be-shown"},
        3,
    ],
)
def test_passthrough_rejects_what_is_not_a_list_of_names(value: Any) -> None:
    with pytest.raises(ValueError, match="eval_env_passthrough") as raised:
        LocalJobConfig(eval_env_passthrough=value)
    assert "must-not-be-shown" not in str(raised.value)


def test_passthrough_of_none_is_empty() -> None:
    """As for SlurmCondaJobConfig.modules: a key left empty in YAML is null."""
    assert LocalJobConfig(eval_env_passthrough=None).eval_env_passthrough == []


def test_hydra_local_job_takes_null_as_empty() -> None:
    with config_root() as configs:
        with initialize_config_dir(version_base=None, config_dir=str(configs)):
            cfg = compose(
                config_name="config", overrides=["local_eval_env_passthrough=null"]
            )
            job_config = instantiate(cfg.job_config)

    assert job_config.eval_env_passthrough == []


def test_passthrough_ignores_case_where_the_platform_does(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    launcher_env = {"OPENAI_API_KEY": "secret"}
    # Set for both halves: the flag is already true at import on Windows.
    monkeypatch.setattr(eval_env_module, "_NAMES_IGNORE_CASE", False)
    assert "OPENAI_API_KEY" not in evaluation_env(launcher_env, ["openai_api_key"])

    monkeypatch.setattr(eval_env_module, "_NAMES_IGNORE_CASE", True)
    assert "OPENAI_API_KEY" in evaluation_env(launcher_env, ["openai_api_key"])


def test_evaluation_env_holds_the_dotenv_setting_once_where_names_ignore_case(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    launcher_env = {SKIP_DOTENV_ENV: "0", SKIP_DOTENV_ENV.lower(): "0", "PATH": "/bin"}

    monkeypatch.setattr(eval_env_module, "_NAMES_IGNORE_CASE", True)
    assert evaluation_env(launcher_env, []) == {"PATH": "/bin", SKIP_DOTENV_ENV: "1"}

    # Where names are case-sensitive the other spelling is another variable.
    monkeypatch.setattr(eval_env_module, "_NAMES_IGNORE_CASE", False)
    assert evaluation_env(launcher_env, []) == {
        "PATH": "/bin",
        SKIP_DOTENV_ENV.lower(): "0",
        SKIP_DOTENV_ENV: "1",
    }


def test_unconventional_key_name_is_not_recognized() -> None:
    """Documented limit: only the listed names and the _API_KEY suffix are dropped."""
    assert not is_provider_credential("VLLM_TOKEN")


@pytest.mark.parametrize(
    "task, expected",
    [
        ("circle_packing", []),
        (
            "novelty_generator",
            [
                "AWS_ACCESS_KEY_ID",
                "AWS_SECRET_ACCESS_KEY",
                "AWS_SESSION_TOKEN",
                "AWS_BEARER_TOKEN_BEDROCK",
            ],
        ),
    ],
)
def test_hydra_local_job_keeps_what_the_task_evaluator_needs(
    task: str, expected: List[str]
) -> None:
    with config_root() as configs:
        with initialize_config_dir(version_base=None, config_dir=str(configs)):
            cfg = compose(config_name="config", overrides=[f"task@_global_={task}"])
            job_config = instantiate(cfg.job_config)

    assert isinstance(job_config, LocalJobConfig)
    assert job_config.eval_env_passthrough == expected
    assert type(job_config.eval_env_passthrough) is list


@pytest.mark.parametrize(
    "setting, expected",
    [("", []), ("local_eval_env_passthrough: [OPENAI_API_KEY]\n", ["OPENAI_API_KEY"])],
)
def test_hydra_local_job_works_under_a_primary_config_of_the_users(
    tmp_path: Path, setting: str, expected: List[str]
) -> None:
    """A primary config other than Shinka's need not define the setting."""
    (tmp_path / "mine.yaml").write_text(
        "defaults:\n"
        "  - _self_\n"
        "  - cluster@_global_: local\n"
        "hydra:\n"
        "  searchpath:\n"
        "    - pkg://shinka.configs\n"
        "distributed_job_config:\n"
        "  eval_program_path: evaluate.py\n" + setting
    )
    with initialize_config_dir(version_base=None, config_dir=str(tmp_path)):
        cfg = compose(config_name="mine")
        job_config = instantiate(cfg.job_config)

    assert isinstance(job_config, LocalJobConfig)
    assert job_config.eval_env_passthrough == expected
    assert type(job_config.eval_env_passthrough) is list


def test_hydra_slurm_job_is_not_given_the_local_setting() -> None:
    with config_root() as configs:
        with initialize_config_dir(version_base=None, config_dir=str(configs)):
            cfg = compose(
                config_name="config",
                overrides=["task@_global_=novelty_generator", "cluster@_global_=remote"],
            )
    assert "eval_env_passthrough" not in cfg.job_config


def _evaluation_environment(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    passthrough: List[str],
    launch: str = "run",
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
        if launch == "run":  # the seed program
            scheduler.run(str(program), str(results_dir))
        else:  # every later candidate
            job = scheduler.submit_async(str(program), str(results_dir))
            assert job.process.wait(timeout=60) == 0
    finally:
        scheduler.shutdown()
    return json.loads((results_dir / "env.json").read_text())


@pytest.mark.parametrize("launch", ["run", "submit_async"])
def test_local_evaluation_process_does_not_see_provider_credentials(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, launch: str
) -> None:
    env = _evaluation_environment(tmp_path, monkeypatch, [], launch)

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


def test_withheld_variables_are_the_credentials_not_passed_through() -> None:
    launcher_env = {
        "PATH": "/bin",
        "OPENAI_API_KEY": "secret",
        "AWS_SECRET_ACCESS_KEY": "secret",
        "ANTHROPIC_API_KEY": "secret",
    }

    withheld = withheld_variables(launcher_env, ["ANTHROPIC_API_KEY"])

    assert withheld == ["AWS_SECRET_ACCESS_KEY", "OPENAI_API_KEY"]
    assert set(evaluation_env(launcher_env, ["ANTHROPIC_API_KEY"])) == {
        "PATH",
        "ANTHROPIC_API_KEY",
        SKIP_DOTENV_ENV,
    }


def _set_launcher_credentials(
    monkeypatch: pytest.MonkeyPatch, credentials: Dict[str, str]
) -> None:
    """Leave this process with exactly these provider credentials."""
    for name in list(os.environ):
        if is_provider_credential(name):
            monkeypatch.delenv(name)
    for name, value in credentials.items():
        monkeypatch.setenv(name, value)


def _passthrough_messages(caplog: pytest.LogCaptureFixture) -> List[logging.LogRecord]:
    return [
        record
        for record in caplog.records
        if "eval_env_passthrough" in record.getMessage()
    ]


def _scheduler_setup_log(
    caplog: pytest.LogCaptureFixture, passthrough: List[str]
) -> List[logging.LogRecord]:
    """What setting up a local scheduler logs about the evaluation environment."""
    caplog.clear()
    with caplog.at_level(logging.INFO, logger=scheduler_module.__name__):
        scheduler = JobScheduler(
            "local", LocalJobConfig(eval_env_passthrough=passthrough)
        )
        scheduler.shutdown()
    return _passthrough_messages(caplog)


def test_scheduler_setup_names_the_variables_it_withholds(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    _set_launcher_credentials(
        monkeypatch,
        {
            "OPENAI_API_KEY": "sk-value-that-must-not-be-logged",
            "WANDB_API_KEY": "wandb-value-that-must-not-be-logged",
            "GEMINI_API_KEY": "kept-value-that-must-not-be-logged",
        },
    )

    records = _scheduler_setup_log(caplog, ["GEMINI_API_KEY"])

    assert len(records) == 1
    message = records[0].getMessage()
    assert records[0].levelno == logging.INFO
    assert "OPENAI_API_KEY, WANDB_API_KEY" in message
    assert "GEMINI_API_KEY" not in message  # passed through, so not withheld
    assert "must-not-be-logged" not in caplog.text


def test_scheduler_setup_logs_nothing_when_nothing_is_withheld(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    _set_launcher_credentials(monkeypatch, {"OPENAI_API_KEY": "secret"})
    assert _scheduler_setup_log(caplog, ["OPENAI_API_KEY"]) == []

    _set_launcher_credentials(monkeypatch, {})
    assert _scheduler_setup_log(caplog, []) == []


def test_withheld_variables_are_logged_once_and_not_per_evaluation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    evaluator = tmp_path / "evaluate.py"
    evaluator.write_text(EVALUATOR)
    _set_launcher_credentials(monkeypatch, {"OPENAI_API_KEY": "secret"})
    monkeypatch.chdir(tmp_path)

    with caplog.at_level(logging.INFO, logger=scheduler_module.__name__):
        scheduler = JobScheduler(
            "local",
            LocalJobConfig(
                eval_program_path=str(evaluator),
                eval_env_passthrough=["SHINKA_TEST_UNSET_API_KEY"],
            ),
        )
        try:
            for generation in range(2):
                program = tmp_path / f"gen_{generation}" / "main.py"
                program.parent.mkdir()
                program.write_text("x = 1\n")
                scheduler.run(str(program), str(program.parent / "results"))
        finally:
            scheduler.shutdown()

    levels = [record.levelno for record in _passthrough_messages(caplog)]
    assert levels == [logging.INFO, logging.WARNING]


def test_unset_passthrough_names_are_found(monkeypatch: pytest.MonkeyPatch) -> None:
    launcher_env = {"OPENAI_API_KEY": "secret", "PATH": "/bin"}
    passthrough = ["OPENAI_API_KEY", "OPENAI_APIKEY", "openai_api_key", "OPENAI_APIKEY"]

    monkeypatch.setattr(eval_env_module, "_NAMES_IGNORE_CASE", False)
    assert unset_passthrough(launcher_env, passthrough) == [
        "OPENAI_APIKEY",
        "openai_api_key",
    ]
    assert unset_passthrough(launcher_env, ["OPENAI_API_KEY", "PATH"]) == []

    monkeypatch.setattr(eval_env_module, "_NAMES_IGNORE_CASE", True)
    assert unset_passthrough(launcher_env, passthrough) == ["OPENAI_APIKEY"]


def test_scheduler_setup_warns_about_passthrough_names_that_are_not_set(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    _set_launcher_credentials(
        monkeypatch, {"OPENAI_API_KEY": "sk-value-that-must-not-be-logged"}
    )
    monkeypatch.delenv("OPENAI_APIKEY", raising=False)

    records = _scheduler_setup_log(caplog, ["OPENAI_APIKEY"])

    warnings = [record for record in records if record.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert "OPENAI_APIKEY" in warnings[0].getMessage()
    assert "must-not-be-logged" not in caplog.text


def test_scheduler_setup_does_not_warn_about_passthrough_names_that_are_set(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    _set_launcher_credentials(monkeypatch, {"OPENAI_API_KEY": "secret"})

    assert _scheduler_setup_log(caplog, ["OPENAI_API_KEY"]) == []
