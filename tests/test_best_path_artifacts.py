"""Files `store_best_path` writes for the code evolution animation."""

from contextlib import closing

import pandas as pd

from shinka.database import DatabaseConfig, Program, ProgramDatabase
from shinka.edit.apply_diff import write_git_diff
from shinka.utils import get_path_to_best_node, load_programs_to_df, store_best_path


def _write_run(db_path, tmp_path, num_children: int) -> None:
    config = DatabaseConfig(db_path=str(db_path), num_islands=1)
    with closing(ProgramDatabase(config, embedding_model="")) as db:
        code = "value = 0\n"
        db.add(
            Program(
                id="g0",
                code=code,
                generation=0,
                correct=True,
                combined_score=0.0,
                metadata={"patch_name": "seed"},
            )
        )
        for generation in range(1, num_children + 1):
            new_code = f"value = {generation}\n"
            diff_path = write_git_diff(
                code, new_code, "original.py", tmp_path / "edit.diff"
            )
            db.add(
                Program(
                    id=f"g{generation}",
                    code=new_code,
                    parent_id=f"g{generation - 1}",
                    generation=generation,
                    correct=True,
                    combined_score=float(generation),
                    code_diff=diff_path.read_text(),
                    metadata={"patch_name": f"step-{generation}"},
                )
            )
            code = new_code


def test_best_path_has_the_seed_code_and_one_patch_per_step(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    _write_run(run_dir / "programs.sqlite", tmp_path, num_children=11)

    # The steps of shinka/plots/code_path_anim.py before it renders.
    df = load_programs_to_df(str(run_dir), verbose=False)
    best_path = get_path_to_best_node(df)
    store_best_path(best_path, str(run_dir))

    best_path_dir = run_dir / "best_path"
    assert (best_path_dir / "code" / "main_0.py").read_text() == "value = 0\n"
    assert (best_path_dir / "code" / "main_11.py").read_text() == "value = 11\n"
    # The seed has no diff, so patch i is the step that produced program i.
    patches = {path.name: path for path in (best_path_dir / "patches").iterdir()}
    assert sorted(patches) == sorted(f"patch_{i}.patch" for i in range(1, 12))
    assert "+value = 10" in patches["patch_10.patch"].read_text()
    assert best_path.patch_name.iloc[1:].tolist() == [
        f"step-{i}" for i in range(1, 12)
    ]


def test_best_path_is_read_from_a_legacy_database_file(tmp_path):
    _write_run(tmp_path / "evolution_db.sqlite", tmp_path, num_children=1)

    df = load_programs_to_df(str(tmp_path), verbose=False)

    assert df is not None
    assert list(df["id"]) == ["g0", "g1"]


def _write_incorrect_run(db_path) -> None:
    config = DatabaseConfig(db_path=str(db_path), num_islands=1)
    with closing(ProgramDatabase(config, embedding_model="")) as db:
        db.add(
            Program(
                id="g0",
                code="value = 0\n",
                generation=0,
                correct=False,
                combined_score=0.0,
                metadata={"patch_name": "seed"},
            )
        )


def test_best_path_is_empty_when_no_program_is_correct(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    _write_incorrect_run(run_dir / "programs.sqlite")

    df = load_programs_to_df(str(run_dir), verbose=False)

    assert df is not None
    assert not df["correct"].any()
    assert get_path_to_best_node(df).empty
    # Nothing to write, so the animation's artifact directory stays absent.
    store_best_path(df, str(run_dir))
    assert not (run_dir / "best_path").exists()


def test_best_path_skips_correct_programs_without_a_score():
    df = pd.DataFrame(
        {
            "id": ["seed", "scored", "unscored"],
            "parent_id": [None, "seed", "seed"],
            "generation": [0, 1, 1],
            "correct": [True, True, True],
            "combined_score": [0.25, 0.5, float("nan")],
            "code": ["value = 0\n", "value = 1\n", "value = 2\n"],
        }
    )

    path = get_path_to_best_node(df)

    assert path["id"].tolist() == ["seed", "scored"]


def test_best_path_is_empty_when_no_correct_program_has_a_score():
    df = pd.DataFrame(
        {
            "id": ["seed", "child"],
            "parent_id": [None, "seed"],
            "generation": [0, 1],
            "correct": [True, True],
            "combined_score": [float("nan"), float("nan")],
            "code": ["value = 0\n", "value = 1\n"],
        }
    )

    assert get_path_to_best_node(df).empty


def test_best_path_reexport_removes_stale_artifacts(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    db_path = run_dir / "programs.sqlite"
    _write_run(db_path, tmp_path, num_children=2)
    df = load_programs_to_df(str(run_dir), verbose=False)
    assert df is not None
    store_best_path(df, str(run_dir))

    best_path_dir = run_dir / "best_path"
    assert (best_path_dir / "patches" / "patch_2.patch").is_file()
    note = best_path_dir / "patches" / "notes.txt"
    note.write_text("keep me")

    # A better program branches directly from the seed, shortening the path.
    config = DatabaseConfig(db_path=str(db_path), num_islands=1)
    with closing(ProgramDatabase(config, embedding_model="")) as db:
        diff_path = write_git_diff(
            "value = 0\n", "value = 3\n", "original.py", tmp_path / "edit.diff"
        )
        db.add(
            Program(
                id="g3",
                code="value = 3\n",
                parent_id="g0",
                generation=3,
                correct=True,
                combined_score=3.0,
                code_diff=diff_path.read_text(),
                metadata={"patch_name": "better-branch"},
            )
        )

    df = load_programs_to_df(str(run_dir), verbose=False)
    assert df is not None
    assert get_path_to_best_node(df)["id"].tolist() == ["g0", "g3"]
    store_best_path(df, str(run_dir))

    assert {p.name for p in (best_path_dir / "patches").iterdir()} == {
        "patch_1.patch",
        "notes.txt",
    }
    assert {p.name for p in (best_path_dir / "code").iterdir()} == {
        "main_0.py",
        "main_1.py",
    }
    assert {p.name for p in (best_path_dir / "meta").iterdir()} == {
        "meta_0.json",
        "meta_1.json",
    }
    assert "+value = 3" in (best_path_dir / "patches" / "patch_1.patch").read_text()
    assert note.read_text() == "keep me"
