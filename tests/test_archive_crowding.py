from collections.abc import Iterator
from pathlib import Path

import pytest

from shinka.database import DatabaseConfig, Program, ProgramDatabase

ARCHIVE_SIZE = 10


@pytest.fixture
def db(tmp_path: Path) -> Iterator[ProgramDatabase]:
    database = ProgramDatabase(
        DatabaseConfig(
            db_path=str(tmp_path / "programs.sqlite"),
            num_islands=1,
            archive_size=ARCHIVE_SIZE,
            archive_selection_strategy="crowding",
            archive_criteria={"combined_score": 1.0, "loc": -0.3},
        )
    )
    yield database
    database.close()


def _add(
    database: ProgramDatabase,
    program_id: str,
    *,
    score: float,
    lines: int,
    group: int,
    second_group: int | None = None,
    parent: str | None = None,
) -> None:
    embedding = [0.0] * ARCHIVE_SIZE
    embedding[group] = 1.0
    if second_group is not None:
        embedding[second_group] = 0.5
    database.add(
        Program(
            id=program_id,
            code="x = 1\n" * lines,
            parent_id=parent,
            correct=True,
            combined_score=score,
            embedding=embedding,
        )
    )


def _fill(database: ProgramDatabase, *, lines_of_best: int) -> None:
    for i in range(ARCHIVE_SIZE - 1):
        _add(database, f"p{i}", score=i, lines=100, group=i)
    _add(database, "p9", score=9, lines=lines_of_best, group=9)


def _fill_two_islands(database: ProgramDatabase) -> None:
    _fill(database, lines_of_best=100)
    database.conn.execute("UPDATE programs SET island_idx = 1 WHERE combined_score < 5")
    database.conn.commit()


def _archive_ids(database: ProgramDatabase) -> set[str]:
    database.cursor.execute("SELECT program_id FROM archive")
    return {row["program_id"] for row in database.cursor.fetchall()}


def test_a_new_best_program_enters_although_it_is_longer(db: ProgramDatabase) -> None:
    _fill(db, lines_of_best=80)

    _add(db, "new_best", score=9.5, lines=120, group=9)

    assert _archive_ids(db) == {f"p{i}" for i in range(9)} | {"new_best"}


@pytest.mark.parametrize("offset", [0, -9])
def test_a_shorter_but_worse_program_enters_next_to_the_best(
    db: ProgramDatabase, offset: int
) -> None:
    _fill(db, lines_of_best=120)
    db.conn.execute(
        "UPDATE programs SET combined_score = combined_score + ?", (offset,)
    )
    db.conn.commit()

    _add(db, "shorter", score=8.5 + offset, lines=80, group=9, second_group=3)

    assert _archive_ids(db) == {f"p{i}" for i in range(10) if i != 3} | {"shorter"}


def test_a_program_that_loses_to_the_next_most_similar_one_stays_out(
    db: ProgramDatabase,
) -> None:
    _fill(db, lines_of_best=120)
    _add(db, "shortest", score=8.5, lines=60, group=8)
    before = _archive_ids(db)

    _add(db, "shorter", score=7.5, lines=80, group=9, second_group=8)

    assert _archive_ids(db) == before


@pytest.mark.parametrize(("lines", "replaces"), [(80, True), (120, False)])
def test_an_equally_good_program_replaces_the_best_when_it_is_shorter(
    db: ProgramDatabase, lines: int, replaces: bool
) -> None:
    _fill(db, lines_of_best=100)

    _add(db, "as_good", score=9, lines=lines, group=9)

    assert ("as_good" in _archive_ids(db)) is replaces
    assert ("p9" in _archive_ids(db)) is not replaces


def test_other_programs_still_compete_with_the_most_similar_one(
    db: ProgramDatabase,
) -> None:
    _fill(db, lines_of_best=100)

    _add(db, "better", score=3.5, lines=100, group=3)
    _add(db, "worse", score=5.5, lines=100, group=6)
    _add(db, "like_the_best", score=8.5, lines=100, group=9)

    assert _archive_ids(db) == {f"p{i}" for i in range(10) if i != 3} | {"better"}


def test_a_new_best_of_an_island_spares_the_better_best_of_another(
    db: ProgramDatabase,
) -> None:
    _fill_two_islands(db)

    _add(db, "new", score=4.5, lines=120, group=9, second_group=4, parent="p4")

    assert _archive_ids(db) == {f"p{i}" for i in range(10) if i != 4} | {"new"}


def test_a_program_similar_to_the_best_of_two_islands_replaces_neither(
    db: ProgramDatabase,
) -> None:
    _fill_two_islands(db)

    _add(db, "new", score=8.5, lines=80, group=9, second_group=4, parent="p8")

    assert {"new", "p4", "p9"} <= _archive_ids(db)


def test_the_best_archived_program_counts_even_if_a_better_one_is_not_archived(
    db: ProgramDatabase,
) -> None:
    _fill(db, lines_of_best=80)
    _add(db, "best", score=9.9, lines=120, group=9)
    # Migration can leave an island's best program unarchived
    db.conn.execute("UPDATE archive SET program_id = 'p9' WHERE program_id = 'best'")
    db.conn.commit()

    _add(db, "better_than_archived", score=9.5, lines=120, group=9)

    assert "better_than_archived" in _archive_ids(db)


def test_the_lowest_ranked_program_leaves_when_no_other_can_be_compared(
    db: ProgramDatabase,
) -> None:
    _fill(db, lines_of_best=120)
    db.conn.execute("UPDATE programs SET island_idx = 1 WHERE id = 'p0'")
    # Programs from before the run had an embedding model
    db.conn.execute("UPDATE programs SET embedding = '[]' WHERE id != 'p9'")
    db.conn.commit()

    _add(db, "shorter", score=8.5, lines=80, group=9, parent="p9")

    assert _archive_ids(db) == {f"p{i}" for i in range(10) if i != 1} | {"shorter"}


def test_archived_programs_without_a_score_do_not_matter(db: ProgramDatabase) -> None:
    _fill(db, lines_of_best=120)
    db.conn.execute("UPDATE programs SET combined_score = NULL WHERE id = 'p0'")
    db.conn.commit()

    _add(db, "shorter", score=8.5, lines=80, group=9, second_group=3)

    assert _archive_ids(db) == {f"p{i}" for i in range(10) if i != 3} | {"shorter"}


def test_archive_size_one_keeps_best_over_shorter_and_replaces_with_higher(
    tmp_path: Path,
) -> None:
    database = ProgramDatabase(
        DatabaseConfig(
            db_path=str(tmp_path / "size_one.sqlite"),
            num_islands=1,
            archive_size=1,
            archive_selection_strategy="crowding",
            # Weight loc higher than combined_score so a shorter worse program
            # would win _is_better if island-best protection did not guard it.
            archive_criteria={"combined_score": 1.0, "loc": -2.0},
        )
    )
    try:
        _add(database, "incumbent", score=5.0, lines=120, group=0)

        _add(database, "shorter_worse", score=4.0, lines=20, group=0)
        assert _archive_ids(database) == {"incumbent"}

        _add(database, "longer_better", score=6.0, lines=200, group=0)
        assert _archive_ids(database) == {"longer_better"}
    finally:
        database.close()


def test_tied_island_bests_allow_replacing_one_then_protect_the_remaining_one(
    db: ProgramDatabase,
) -> None:
    for i in range(ARCHIVE_SIZE - 2):
        _add(db, f"p{i}", score=i, lines=100, group=i)
    _add(db, "p8", score=9, lines=120, group=8)
    _add(db, "p9", score=9, lines=120, group=9)

    _add(db, "shorter_1", score=8.5, lines=80, group=9, second_group=3)
    assert _archive_ids(db) == {f"p{i}" for i in range(9)} | {"shorter_1"}

    _add(db, "shorter_2", score=8.5, lines=80, group=8, second_group=3)
    assert _archive_ids(db) == (
        {f"p{i}" for i in range(9) if i != 3} | {"shorter_1", "shorter_2"}
    )


def test_program_losing_to_lowest_ranked_fallback_stays_out(
    db: ProgramDatabase,
) -> None:
    _fill(db, lines_of_best=120)
    _add(db, "shortest", score=8.5, lines=60, group=8)
    # Give p0..p7 their own islands so only "shortest" is unprotected on island 0.
    db.conn.execute(
        "UPDATE programs SET island_idx = CAST(combined_score AS INTEGER) + 1 "
        "WHERE combined_score < 8"
    )
    db.conn.execute("UPDATE programs SET embedding = '[]' WHERE id != 'p9'")
    db.conn.commit()
    before = _archive_ids(db)

    _add(db, "shorter", score=8.0, lines=80, group=9, parent="p9")

    assert _archive_ids(db) == before


def test_global_best_from_unrepresented_island_enters_when_archive_smaller_than_islands(
    tmp_path: Path,
) -> None:
    database = ProgramDatabase(
        DatabaseConfig(
            db_path=str(tmp_path / "small_archive.sqlite"),
            num_islands=3,
            archive_size=2,
            archive_selection_strategy="crowding",
            archive_criteria={"combined_score": 1.0, "loc": -0.3},
        )
    )
    try:
        _add(database, "seed", score=1.0, lines=100, group=0)
        database.cursor.execute("SELECT id, island_idx FROM programs")
        seeds = {row["island_idx"]: row["id"] for row in database.cursor.fetchall()}
        # Initial island copying inserts every seed copy into archive regardless of
        # archive_size; trim island 2's seed so the archive is full at size 2 with
        # islands 0 and 1 represented and island 2 unrepresented.
        database.conn.execute("DELETE FROM archive WHERE program_id = ?", (seeds[2],))
        database.conn.commit()

        _add(database, "island0_best", score=5.0, lines=100, group=0, parent=seeds[0])
        _add(database, "island1_best", score=8.0, lines=100, group=1, parent=seeds[1])
        assert _archive_ids(database) == {"island0_best", "island1_best"}

        # A non-global best from island 2 cannot evict protected island bests.
        _add(
            database,
            "island2_mid",
            score=6.0,
            lines=80,
            group=1,
            parent=seeds[2],
        )
        assert _archive_ids(database) == {"island0_best", "island1_best"}

        # A new global best from island 2 replaces the lowest-ranked archived program.
        _add(
            database,
            "island2_global_best",
            score=10.0,
            lines=120,
            group=1,
            parent=seeds[2],
        )
        assert _archive_ids(database) == {"island1_best", "island2_global_best"}
    finally:
        database.close()
