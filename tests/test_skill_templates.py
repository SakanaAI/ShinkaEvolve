import os
import re
import shutil
import sqlite3
import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest
import yaml

import shinka.cli.run as cli_run

ROOT = Path(__file__).resolve().parents[1]
EVALUATOR = """
import argparse, json, pathlib
parser = argparse.ArgumentParser()
parser.add_argument("--program_path")
parser.add_argument("--results_dir")
results = pathlib.Path(parser.parse_args().results_dir)
(results / "metrics.json").write_text(json.dumps({"combined_score": 3.0}))
(results / "correct.json").write_text(json.dumps({"correct": True}))
"""
INITIAL_PROGRAM = "# EVOLVE-BLOCK-START\nx = 1\n# EVOLVE-BLOCK-END\n"

INITIAL_PROGRAM_ONLY = {
    "num_generations": 1,
    "results_dir": "results",
    "llm_models": ["local/unused@http://localhost:1/v1"],
    "meta_llm_models": None,
    "novelty_llm_models": None,
    "embedding_model": None,
}


@pytest.mark.parametrize("skill", ["shinka-setup", "shinka-convert"])
def test_run_evo_template_evaluates_the_initial_program(
    tmp_path: Path, skill: str
) -> None:
    scripts = ROOT / "skills" / skill / "scripts"
    shutil.copy(scripts / "run_evo.py", tmp_path)
    (tmp_path / "evaluate.py").write_text(EVALUATOR, encoding="utf-8")
    (tmp_path / "initial.py").write_text(INITIAL_PROGRAM, encoding="utf-8")
    config = yaml.safe_load((scripts / "shinka.yaml").read_text(encoding="utf-8"))
    config["evo_config"] |= INITIAL_PROGRAM_ONLY
    (tmp_path / "shinka.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")

    run = subprocess.run(
        [sys.executable, "run_evo.py"],
        cwd=tmp_path,
        env={
            **os.environ,
            "PYTHONPATH": str(ROOT),
            "SHINKA_PRICING_MODE": "offline",
            "SHINKA_CACHE_DIR": str(tmp_path),
        },
        capture_output=True,
        text=True,
        timeout=120,
    )

    assert run.returncode == 0, run.stderr[-2000:]
    with sqlite3.connect(tmp_path / "results" / "programs.sqlite") as db:
        scores = db.execute("SELECT DISTINCT combined_score FROM programs")
        assert scores.fetchall() == [(3.0,)]


def _arguments_from_bash(command: str) -> list[str]:
    command = command.replace("<task_dir>", ".").replace("<results_dir>", "results")
    run = subprocess.run(
        ["bash", "-c", "shinka_run() { printf '%s\\0' \"$@\"; }\n" + command],
        capture_output=True,
        text=True,
    )
    # A comment between the options cuts the command, and bash then runs the rest.
    assert run.returncode == 0, run.stderr
    return run.stdout.split("\0")[:-1]


def test_the_next_batch_changes_only_the_total_and_the_prompt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "evaluate.py").write_text(EVALUATOR, encoding="utf-8")
    (tmp_path / "initial.py").write_text(INITIAL_PROGRAM, encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    runner = Mock()
    monkeypatch.setattr(cli_run, "ShinkaEvolveRunner", runner)

    skill = (ROOT / "skills" / "shinka-run" / "SKILL.md").read_text(encoding="utf-8")
    for command in re.findall(r"^shinka_run \\\n.*?(?=^```)", skill, re.M | re.S):
        cli_run.main(_arguments_from_bash(command))

    first, second = (call.kwargs for call in runner.call_args_list)
    old, new = first["evo_config"], second["evo_config"]
    # The skill and docs/agentic_usage.md both say that this batch adds 20.
    assert new.num_generations == old.num_generations + 20
    assert new.task_sys_msg != old.task_sys_msg
    # Shinka reloads no option, so the next batch has to repeat all the others.
    new.num_generations, new.task_sys_msg = old.num_generations, old.task_sys_msg
    assert second == first
