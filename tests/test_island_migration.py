import pytest

from shinka.database import DatabaseConfig, Program, ProgramDatabase


def _populated_db(db_path: str) -> ProgramDatabase:
    db = ProgramDatabase(
        config=DatabaseConfig(
            db_path=db_path, num_islands=2, migration_rate=0.5, archive_size=0
        )
    )
    for island in range(2):
        for rank, score in enumerate([0.9, 0.5, 0.4, 0.3]):
            program_id = f"i{island}_{rank}"
            db.add(
                Program(
                    id=program_id,
                    code=f"x = {island}{rank}\n",
                    correct=True,
                    combined_score=score,
                    generation=1,
                    island_idx=island,
                )
            )
            db.cursor.execute(
                "UPDATE programs SET island_idx = ? WHERE id = ?",
                (island, program_id),
            )
            db.conn.commit()
    # Drop the automatic copy of the first program, so each island holds only
    # the four programs above
    db.cursor.execute("DELETE FROM programs WHERE id NOT LIKE 'i%'")
    db.conn.commit()
    return db


def test_migration_counts_come_from_pre_migration_populations(tmp_path):
    # Each island holds 1 elite + 3 programs, so with rate 0.5 it sends exactly 2
    # of its own programs and keeps its elite, regardless of what arrives from
    # the other island. Repeated because migrants are drawn at random.
    for trial in range(20):
        db = _populated_db(str(tmp_path / f"migration_{trial}.db"))
        try:
            assert db.island_manager.perform_migration(current_generation=10)
            db.cursor.execute("SELECT id, island_idx FROM programs")
            islands = {row["id"]: row["island_idx"] for row in db.cursor.fetchall()}
            for island in range(2):
                own = [pid for pid in islands if pid.startswith(f"i{island}_")]
                moved = [pid for pid in own if islands[pid] != island]
                assert len(moved) == 2, (trial, island, moved)
                assert islands[f"i{island}_0"] == island
        finally:
            db.close()


@pytest.mark.parametrize("num_islands", [1, 2])
def test_spawned_island_sends_and_receives_programs(tmp_path, num_islands):
    db = ProgramDatabase(
        config=DatabaseConfig(
            db_path=str(tmp_path / "migration.db"),
            num_islands=num_islands,
            migration_rate=0.5,
        )
    )
    try:
        db.add(Program(id="seed", code="x = 0\n", correct=True, combined_score=0.1))
        assert db.island_manager.spawn_new_island()
        roots = {
            row["island_idx"]: row["id"]
            for row in db.cursor.execute("SELECT id, island_idx FROM programs")
        }
        spawned = num_islands
        assert sorted(roots) == list(range(num_islands + 1))
        for island, root in roots.items():
            for rank in range(5):
                db.add(
                    Program(
                        id=f"i{island}_{rank}",
                        code=f"x = {island}{rank}\n",
                        correct=True,
                        combined_score=0.9 - 0.1 * rank,
                        generation=1,
                        parent_id=root,
                    )
                )

        # Destinations are drawn at random, so allow several rounds
        for generation in range(10, 210, 10):
            assert db.island_manager.perform_migration(generation)
        moves = {
            (move["from"], move["to"])
            for program in db.get_all_programs()
            for move in program.migration_history
        }
        assert any(source == spawned for source, _ in moves)
        assert any(dest == spawned for _, dest in moves)
    finally:
        db.close()


def test_single_island_does_not_migrate(tmp_path):
    db = ProgramDatabase(
        config=DatabaseConfig(
            db_path=str(tmp_path / "migration.db"), num_islands=1, migration_rate=0.5
        )
    )
    try:
        for i in range(4):
            db.add(
                Program(
                    id=f"p{i}",
                    code=f"x = {i}\n",
                    correct=True,
                    combined_score=0.1 * i,
                    generation=i,
                    parent_id="p0" if i else None,
                )
            )
        assert not db.island_manager.perform_migration(current_generation=10)
    finally:
        db.close()
