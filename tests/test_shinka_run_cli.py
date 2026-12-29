from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

import shinka.cli.run as cli_run


def _make_task_dir(tmp_path: Path, *, include_evaluate: bool = True) -> Path:
    task_dir = tmp_path / "task"
    task_dir.mkdir()
    if include_evaluate:
        (task_dir / "evaluate.py").write_text(
            "def main(program_path: str, results_dir: str):\n    pass\n",
            encoding="utf-8",
        )
    (task_dir / "initial.py").write_text(
        "# EVOLVE-BLOCK-START\ndef run():\n    return 0\n# EVOLVE-BLOCK-END\n",
        encoding="utf-8",
    )
    return task_dir


class _DummyRunner:
    last_kwargs = None
    run_calls = 0

    def __init__(self, **kwargs):
        _DummyRunner.last_kwargs = kwargs

    def run(self):
        _DummyRunner.run_calls += 1


def _reset_dummy_runner() -> None:
    _DummyRunner.last_kwargs = None
    _DummyRunner.run_calls = 0


def test_shinka_run_help_is_detailed(capsys):
    with pytest.raises(SystemExit) as exc_info:
        cli_run.main(["--help"])
    assert exc_info.value.code == 0

    help_output = capsys.readouterr().out
    assert "Task directory contract" in help_output
    assert "initial.<ext>" in help_output
    assert "--set NS.FIELD=VALUE" in help_output
    assert "--config-fname" in help_output
    assert "unknown namespace/field: non-zero exit" in help_output
    assert "--results_dir always sets evo.results_dir" in help_output


def test_shinka_run_happy_path_with_authoritative_overrides(tmp_path, monkeypatch):
    _reset_dummy_runner()
    task_dir = _make_task_dir(tmp_path)
    results_dir = tmp_path / "results"
    monkeypatch.setattr(cli_run, "ShinkaEvolveRunner", _DummyRunner)

    exit_code = cli_run.main(
        [
            "--task-dir",
            str(task_dir),
            "--results_dir",
            str(results_dir),
            "--num_generations",
            "7",
            "--set",
            "evo.results_dir=should_not_win",
            "--set",
            "evo.num_generations=999",
            "--set",
            "db.num_islands=2",
            "--set",
            "job.time=00:03:00",
            "--set",
            "job.eval_program_path=should_not_win",
        ]
    )

    assert exit_code == 0
    assert _DummyRunner.run_calls == 1
    assert _DummyRunner.last_kwargs is not None

    evo_config = _DummyRunner.last_kwargs["evo_config"]
    db_config = _DummyRunner.last_kwargs["db_config"]
    job_config = _DummyRunner.last_kwargs["job_config"]
    init_program_str = _DummyRunner.last_kwargs["init_program_str"]
    evaluate_str = _DummyRunner.last_kwargs["evaluate_str"]

    assert evo_config.results_dir == str(results_dir.resolve())
    assert evo_config.num_generations == 7
    assert evo_config.task_sys_msg is not None
    assert evo_config.patch_types == ["diff", "full", "cross"]
    assert evo_config.patch_type_probs == [0.6, 0.3, 0.1]
    assert evo_config.max_patch_attempts == 1
    assert evo_config.llm_models == [
        "gpt-6.1-terra",
        "gemini-3-flash-preview",
        "gemini-3.1-pro-preview",
        "gpt-5.4",
    ]
    assert evo_config.llm_dynamic_selection == "ucb"
    assert evo_config.llm_dynamic_selection_kwargs == {"cost_aware_coef": 0.5}
    assert evo_config.llm_kwargs == {
        "temperatures": [0.0, 0.5, 1.0],
        "max_tokens": 16384,
    }
    assert evo_config.meta_rec_interval == 10
    assert evo_config.embedding_model == "text-embedding-3-small"
    assert evo_config.code_embed_sim_threshold == pytest.approx(0.99)
    assert db_config.num_islands == 2
    assert db_config.archive_size == 40
    assert db_config.num_archive_inspirations == 1
    assert db_config.num_top_k_inspirations == 1
    assert db_config.migration_rate == pytest.approx(0.0)
    assert db_config.parent_selection_strategy == "weighted"
    assert job_config.time == "00:03:00"
    assert not hasattr(evo_config, "max_proposal_jobs")
    assert not hasattr(evo_config, "max_db_workers")
    assert "def run" in init_program_str
    assert "def main" in evaluate_str
    assert job_config.eval_program_path == str(task_dir.resolve() / "evaluate.py")


def test_evaluator_can_use_files_next_to_it(tmp_path, monkeypatch):
    monkeypatch.setenv("SHINKA_PRICING_MODE", "offline")
    monkeypatch.setenv("SHINKA_CACHE_DIR", str(tmp_path))
    task_dir = _make_task_dir(tmp_path)
    results_dir = tmp_path / "results"
    (task_dir / "helper.py").write_text("DATA = 'data.json'\n", encoding="utf-8")
    (task_dir / "data.json").write_text('{"combined_score": 3.0}', encoding="utf-8")
    (task_dir / "evaluate.py").write_text(
        "import argparse, json, pathlib\n"
        "from helper import DATA\n"
        "parser = argparse.ArgumentParser()\n"
        "parser.add_argument('--program_path')\n"
        "parser.add_argument('--results_dir')\n"
        "results = pathlib.Path(parser.parse_args().results_dir)\n"
        "metrics = pathlib.Path(__file__).with_name(DATA).read_text()\n"
        "(results / 'metrics.json').write_text(metrics)\n"
        "(results / 'correct.json').write_text(json.dumps({'correct': True}))\n",
        encoding="utf-8",
    )

    cli_run.main(
        [
            "--task-dir",
            str(task_dir),
            "--results_dir",
            str(results_dir),
            "--num_generations",
            "1",
            "--no-verbose",
            "--set",
            'evo.llm_models=["local/unused@http://localhost:1/v1"]',
            "--set",
            "evo.embedding_model=null",
        ]
    )

    with sqlite3.connect(results_dir / "programs.sqlite") as db:
        seed = db.execute("SELECT DISTINCT correct, combined_score FROM programs")
        assert seed.fetchall() == [(1, 3.0)]
    assert (results_dir / "evaluate.py").is_file()  # the copy stays as a record


@pytest.mark.parametrize("extension", [".f90", ".f95", ".f03", ".f08"])
def test_shinka_run_infers_fortran_initial_extensions(
    tmp_path,
    monkeypatch,
    extension,
):
    _reset_dummy_runner()
    task_dir = _make_task_dir(tmp_path)
    (task_dir / "initial.py").unlink()
    (task_dir / f"initial{extension}").write_text(
        "! EVOLVE-BLOCK-START\n"
        "integer function run()\n"
        "    run = 0\n"
        "end function run\n"
        "! EVOLVE-BLOCK-END\n",
        encoding="utf-8",
    )
    results_dir = tmp_path / f"results_fortran_{extension[1:]}"
    monkeypatch.setattr(cli_run, "ShinkaEvolveRunner", _DummyRunner)

    exit_code = cli_run.main(
        [
            "--task-dir",
            str(task_dir),
            "--results_dir",
            str(results_dir),
            "--num_generations",
            "2",
        ]
    )

    assert exit_code == 0
    evo_config = _DummyRunner.last_kwargs["evo_config"]
    assert evo_config.language == "fortran"
    assert evo_config.init_program_path.endswith(f"initial{extension}")


def test_shinka_run_infers_go_initial_extension(tmp_path, monkeypatch):
    _reset_dummy_runner()
    task_dir = _make_task_dir(tmp_path)
    (task_dir / "initial.py").unlink()
    (task_dir / "initial.go").write_text(
        "// EVOLVE-BLOCK-START\n"
        "func run() int { return 0 }\n"
        "// EVOLVE-BLOCK-END\n",
        encoding="utf-8",
    )
    results_dir = tmp_path / "results_go"
    monkeypatch.setattr(cli_run, "ShinkaEvolveRunner", _DummyRunner)

    exit_code = cli_run.main(
        [
            "--task-dir",
            str(task_dir),
            "--results_dir",
            str(results_dir),
            "--num_generations",
            "2",
        ]
    )

    assert exit_code == 0
    evo_config = _DummyRunner.last_kwargs["evo_config"]
    assert evo_config.language == "go"
    assert evo_config.init_program_path.endswith("initial.go")


def test_shinka_run_infers_verilog_initial_extension(tmp_path, monkeypatch):
    _reset_dummy_runner()
    task_dir = _make_task_dir(tmp_path)
    (task_dir / "initial.py").unlink()
    (task_dir / "initial.sv").write_text(
        "// EVOLVE-BLOCK-START\n"
        "module main;\n"
        "endmodule\n"
        "// EVOLVE-BLOCK-END\n",
        encoding="utf-8",
    )
    results_dir = tmp_path / "results_verilog"
    monkeypatch.setattr(cli_run, "ShinkaEvolveRunner", _DummyRunner)

    exit_code = cli_run.main(
        [
            "--task-dir",
            str(task_dir),
            "--results_dir",
            str(results_dir),
            "--num_generations",
            "2",
        ]
    )

    assert exit_code == 0
    evo_config = _DummyRunner.last_kwargs["evo_config"]
    assert evo_config.language == "verilog"
    assert evo_config.init_program_path.endswith("initial.sv")


def test_shinka_run_prefers_python_over_fortran_initial(tmp_path):
    task_dir = _make_task_dir(tmp_path)
    (task_dir / "initial.f90").write_text(
        "! EVOLVE-BLOCK-START\n"
        "integer function run()\n"
        "    run = 0\n"
        "end function run\n"
        "! EVOLVE-BLOCK-END\n",
        encoding="utf-8",
    )

    assert cli_run._detect_initial_program(task_dir) == task_dir / "initial.py"


def test_shinka_run_prefers_python_over_go_initial(tmp_path):
    task_dir = _make_task_dir(tmp_path)
    (task_dir / "initial.go").write_text(
        "// EVOLVE-BLOCK-START\n"
        "func run() int { return 0 }\n"
        "// EVOLVE-BLOCK-END\n",
        encoding="utf-8",
    )

    assert cli_run._detect_initial_program(task_dir) == task_dir / "initial.py"


def test_shinka_run_ignores_initial_directories(tmp_path):
    (tmp_path / "initial.py").mkdir()
    initial = tmp_path / "initial.rs"
    initial.write_text("fn run() {}", encoding="utf-8")

    assert cli_run._detect_initial_program(tmp_path) == initial


def test_shinka_run_applies_priority_to_uppercase_suffix(tmp_path):
    initial = tmp_path / "initial.PY"
    initial.write_text("def run(): pass", encoding="utf-8")
    (tmp_path / "initial.json").write_text("{}", encoding="utf-8")

    assert cli_run._detect_initial_program(tmp_path) == initial
    assert cli_run._infer_language(initial) == "python"


def test_shinka_run_requires_initial_file_not_directory(tmp_path):
    (tmp_path / "initial.py").mkdir()

    with pytest.raises(FileNotFoundError, match=r"No initial\.<ext> found"):
        cli_run._detect_initial_program(tmp_path)


def test_shinka_run_prefers_canonical_suffix_when_priorities_tie(tmp_path):
    initial = tmp_path / "initial.py"
    initial.write_text("def run(): pass", encoding="utf-8")
    alternate = tmp_path / "initial.PY"
    if alternate.exists():
        pytest.skip("filesystem does not distinguish filename case")
    alternate.write_text("def run(): pass", encoding="utf-8")

    assert cli_run._detect_initial_program(tmp_path) == initial


def test_shinka_run_preserves_order_for_unsupported_suffixes(tmp_path):
    initial = tmp_path / "initial.ZZ"
    initial.write_text("", encoding="utf-8")
    (tmp_path / "initial.aaa").write_text("", encoding="utf-8")

    assert cli_run._detect_initial_program(tmp_path) == initial
    with pytest.raises(ValueError, match=r"Unsupported initial program extension '\.zz'"):
        cli_run._infer_language(initial)


def test_shinka_run_parses_json_overrides(tmp_path, monkeypatch):
    _reset_dummy_runner()
    task_dir = _make_task_dir(tmp_path)
    results_dir = tmp_path / "results_json"
    monkeypatch.setattr(cli_run, "ShinkaEvolveRunner", _DummyRunner)

    cli_run.main(
        [
            "--task-dir",
            str(task_dir),
            "--results_dir",
            str(results_dir),
            "--num_generations",
            "3",
            "--set",
            'evo.llm_models=["gpt-5-mini","gpt-5-nano"]',
            "--set",
            'job.extra_cmd_args={"seed":42}',
        ]
    )

    evo_config = _DummyRunner.last_kwargs["evo_config"]
    job_config = _DummyRunner.last_kwargs["job_config"]
    assert evo_config.llm_models == ["gpt-5-mini", "gpt-5-nano"]
    assert job_config.extra_cmd_args == {"seed": 42}


def test_shinka_run_parses_activate_script_override(tmp_path, monkeypatch):
    _reset_dummy_runner()
    task_dir = _make_task_dir(tmp_path)
    results_dir = tmp_path / "results_activate_script"
    monkeypatch.setattr(cli_run, "ShinkaEvolveRunner", _DummyRunner)

    cli_run.main(
        [
            "--task-dir",
            str(task_dir),
            "--results_dir",
            str(results_dir),
            "--num_generations",
            "3",
            "--set",
            "job.activate_script=.venv/bin/activate",
        ]
    )

    job_config = _DummyRunner.last_kwargs["job_config"]
    assert job_config.activate_script == ".venv/bin/activate"


def test_shinka_run_defaults_to_verbose_logging(tmp_path, monkeypatch):
    _reset_dummy_runner()
    task_dir = _make_task_dir(tmp_path)
    results_dir = tmp_path / "results_default_verbose"
    monkeypatch.setattr(cli_run, "ShinkaEvolveRunner", _DummyRunner)

    cli_run.main(
        [
            "--task-dir",
            str(task_dir),
            "--results_dir",
            str(results_dir),
            "--num_generations",
            "3",
        ]
    )

    assert _DummyRunner.last_kwargs is not None
    assert _DummyRunner.last_kwargs["verbose"] is True
    assert _DummyRunner.last_kwargs["banner_style"] == "minimal"


def test_shinka_run_allows_disabling_verbose_logging(tmp_path, monkeypatch):
    _reset_dummy_runner()
    task_dir = _make_task_dir(tmp_path)
    results_dir = tmp_path / "results_no_verbose"
    monkeypatch.setattr(cli_run, "ShinkaEvolveRunner", _DummyRunner)

    cli_run.main(
        [
            "--task-dir",
            str(task_dir),
            "--results_dir",
            str(results_dir),
            "--num_generations",
            "3",
            "--no-verbose",
        ]
    )

    assert _DummyRunner.last_kwargs is not None
    assert _DummyRunner.last_kwargs["verbose"] is False
    assert _DummyRunner.last_kwargs["banner_style"] == "minimal"


def test_shinka_run_loads_optional_config_yaml_with_precedence(tmp_path, monkeypatch):
    _reset_dummy_runner()
    task_dir = _make_task_dir(tmp_path)
    (task_dir / "shinka.yaml").write_text(
        (
            "max_evaluation_jobs: 8\n"
            "max_proposal_jobs: 7\n"
            "max_db_workers: 6\n"
            "verbose: true\n"
            "debug: true\n"
            "db_config:\n"
            "  num_islands: 4\n"
            "job_config:\n"
            "  time: 00:04:00\n"
            "evo_config:\n"
            "  num_generations: 999\n"
            "  results_dir: from_config\n"
            '  llm_models: ["gpt-5-nano"]\n'
        ),
        encoding="utf-8",
    )
    results_dir = tmp_path / "results_config"
    monkeypatch.setattr(cli_run, "ShinkaEvolveRunner", _DummyRunner)

    cli_run.main(
        [
            "--task-dir",
            str(task_dir),
            "--config-fname",
            "shinka.yaml",
            "--results_dir",
            str(results_dir),
            "--num_generations",
            "3",
            "--max-db-workers",
            "9",
            "--set",
            "db.num_islands=2",
            "--set",
            'evo.llm_models=["gpt-5-mini"]',
        ]
    )

    assert _DummyRunner.last_kwargs is not None
    evo_config = _DummyRunner.last_kwargs["evo_config"]
    db_config = _DummyRunner.last_kwargs["db_config"]
    job_config = _DummyRunner.last_kwargs["job_config"]

    assert evo_config.results_dir == str(results_dir.resolve())
    assert evo_config.num_generations == 3
    assert evo_config.llm_models == ["gpt-5-mini"]
    assert db_config.num_islands == 2
    assert job_config.time == "00:04:00"
    assert _DummyRunner.last_kwargs["max_evaluation_jobs"] == 8
    assert _DummyRunner.last_kwargs["max_proposal_jobs"] == 7
    assert _DummyRunner.last_kwargs["max_db_workers"] == 9
    assert _DummyRunner.last_kwargs["verbose"] is True
    assert _DummyRunner.last_kwargs["debug"] is True


def test_shinka_run_respects_config_verbose_false(tmp_path, monkeypatch):
    _reset_dummy_runner()
    task_dir = _make_task_dir(tmp_path)
    (task_dir / "shinka.yaml").write_text(
        "verbose: false\n",
        encoding="utf-8",
    )
    results_dir = tmp_path / "results_config_no_verbose"
    monkeypatch.setattr(cli_run, "ShinkaEvolveRunner", _DummyRunner)

    cli_run.main(
        [
            "--task-dir",
            str(task_dir),
            "--config-fname",
            "shinka.yaml",
            "--results_dir",
            str(results_dir),
            "--num_generations",
            "3",
        ]
    )

    assert _DummyRunner.last_kwargs is not None
    assert _DummyRunner.last_kwargs["verbose"] is False


def test_shinka_run_invalid_config_field_fails(tmp_path):
    task_dir = _make_task_dir(tmp_path)
    (task_dir / "bad.yaml").write_text(
        "evo_config:\n  unknown_field: 1\n",
        encoding="utf-8",
    )
    with pytest.raises(SystemExit) as exc_info:
        cli_run.main(
            [
                "--task-dir",
                str(task_dir),
                "--config-fname",
                "bad.yaml",
                "--results_dir",
                str(tmp_path / "results"),
                "--num_generations",
                "5",
            ]
        )
    assert exc_info.value.code == 2


def test_shinka_run_rejects_nested_concurrency_config(tmp_path):
    task_dir = _make_task_dir(tmp_path)
    (task_dir / "bad.yaml").write_text(
        ("evo_config:\n  max_proposal_jobs: 3\n  max_db_workers: 2\n"),
        encoding="utf-8",
    )
    with pytest.raises(SystemExit) as exc_info:
        cli_run.main(
            [
                "--task-dir",
                str(task_dir),
                "--config-fname",
                "bad.yaml",
                "--results_dir",
                str(tmp_path / "results"),
                "--num_generations",
                "5",
            ]
        )
    assert exc_info.value.code == 2


def test_shinka_run_unknown_override_field_fails(tmp_path):
    task_dir = _make_task_dir(tmp_path)
    with pytest.raises(SystemExit) as exc_info:
        cli_run.main(
            [
                "--task-dir",
                str(task_dir),
                "--results_dir",
                str(tmp_path / "results"),
                "--num_generations",
                "5",
                "--set",
                "evo.unknown_field=1",
            ]
        )
    assert exc_info.value.code == 2


def test_shinka_run_invalid_override_type_fails(tmp_path):
    task_dir = _make_task_dir(tmp_path)
    with pytest.raises(SystemExit) as exc_info:
        cli_run.main(
            [
                "--task-dir",
                str(task_dir),
                "--results_dir",
                str(tmp_path / "results"),
                "--num_generations",
                "5",
                "--set",
                "evo.max_patch_attempts=not_an_int",
            ]
        )
    assert exc_info.value.code == 2


def test_shinka_run_requires_evaluate_file(tmp_path):
    task_dir = _make_task_dir(tmp_path, include_evaluate=False)
    with pytest.raises(SystemExit) as exc_info:
        cli_run.main(
            [
                "--task-dir",
                str(task_dir),
                "--results_dir",
                str(tmp_path / "results"),
                "--num_generations",
                "5",
            ]
        )
    assert exc_info.value.code == 2


@pytest.mark.parametrize("name", ["evaluate.py", "initial.py"])
@pytest.mark.parametrize("content", ["", " \n\t\n"])
def test_shinka_run_refuses_an_empty_task_file(
    tmp_path, monkeypatch, capsys, name, content
):
    task_dir = _make_task_dir(tmp_path)
    (task_dir / name).write_text(content, encoding="utf-8")
    monkeypatch.setattr(cli_run, "ShinkaEvolveRunner", _DummyRunner)
    with pytest.raises(SystemExit) as exc_info:
        cli_run.main(
            [
                "--task-dir",
                str(task_dir),
                "--results_dir",
                str(tmp_path / "results"),
                "--num_generations",
                "5",
            ]
        )
    assert exc_info.value.code == 2
    assert f"{name} is empty" in capsys.readouterr().err


def test_dataclass_defaults_match_shared_baseline():
    evo_config = cli_run.EvolutionConfig()
    db_config = cli_run.DatabaseConfig()
    job_config = cli_run.LocalJobConfig()

    assert evo_config.task_sys_msg is not None
    assert evo_config.patch_types == ["diff", "full", "cross"]
    assert evo_config.patch_type_probs == [0.6, 0.3, 0.1]
    assert evo_config.num_generations == 50
    assert evo_config.max_patch_attempts == 1
    assert evo_config.llm_models == [
        "gpt-6.1-terra",
        "gemini-3-flash-preview",
        "gemini-3.1-pro-preview",
        "gpt-5.4",
    ]
    assert evo_config.llm_dynamic_selection == "ucb"
    assert evo_config.llm_dynamic_selection_kwargs == {"cost_aware_coef": 0.5}
    assert evo_config.llm_kwargs == {
        "temperatures": [0.0, 0.5, 1.0],
        "max_tokens": 16384,
    }
    assert evo_config.meta_rec_interval == 10
    assert evo_config.embedding_model == "text-embedding-3-small"
    assert evo_config.code_embed_sim_threshold == pytest.approx(0.99)
    assert evo_config.enable_controlled_oversubscription is False

    assert db_config.num_islands == 2
    assert db_config.archive_size == 40
    assert db_config.num_archive_inspirations == 1
    assert db_config.num_top_k_inspirations == 1
    assert db_config.migration_interval == 10
    assert db_config.migration_rate == pytest.approx(0.0)
    assert db_config.parent_selection_strategy == "weighted"
    assert db_config.parent_selection_lambda == pytest.approx(10.0)
    assert db_config.enable_dynamic_islands is False

    assert job_config.time is None
    assert job_config.conda_env is None
    assert job_config.activate_script is None
