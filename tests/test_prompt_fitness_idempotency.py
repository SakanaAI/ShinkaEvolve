"""Regression tests for atomic and idempotent SystemPromptDatabase updates."""

import sqlite3
import threading
from pathlib import Path
from typing import Optional

import pytest

from shinka.database.prompt_dbase import (
    SystemPrompt,
    SystemPromptConfig,
    SystemPromptDatabase,
    prompt_db_retry,
)


def _stored_metadata(db_path: Path, key: str) -> Optional[str]:
    conn = sqlite3.connect(str(db_path))
    try:
        row = conn.execute(
            "SELECT value FROM prompt_metadata_store WHERE key = ?", (key,)
        ).fetchone()
    finally:
        conn.close()
    return row[0] if row else None


class TestAtomicPromptDbWrites:
    """Retryable prompt DB writes roll back cleanly instead of split-committing."""

    @pytest.fixture(autouse=True)
    def _no_retry_sleep(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr("shinka.database.prompt_dbase.time.sleep", lambda _: None)

    def test_update_fitness_rolls_back_on_best_prompt_retry(
        self, tmp_path: Path
    ) -> None:
        db_path = tmp_path / "retry.sqlite"
        cfg = SystemPromptConfig(db_path=str(db_path), min_programs_for_fitness=2)
        db = SystemPromptDatabase(cfg)
        try:
            db.add(SystemPrompt(id="p_retry", prompt_text="prompt"))
            orig_best = db._update_best_prompt
            calls = 0

            def fail_once() -> None:
                nonlocal calls
                calls += 1
                if calls == 1:
                    raise sqlite3.OperationalError("database is locked")
                orig_best()

            db._update_best_prompt = fail_once  # type: ignore[method-assign]
            db.update_fitness(
                "p_retry",
                percentile=0.9,
                program_id="prog-retry",
                correct=True,
                program_score=9.0,
            )

            assert calls == 2
            row = db.get("p_retry")
            assert row is not None
            assert row.program_count == 1
            assert row.correct_program_count == 1
            assert row.program_ids == ["prog-retry"]
            assert row.program_scores == [9.0]
            assert row.fitness == pytest.approx(0.9)
        finally:
            db.close()

    def test_update_fitness_rolls_back_anonymous_failed_trial_on_retry(
        self, tmp_path: Path
    ) -> None:
        """A failed patch trial (program_id=None) also counts once across retry."""
        db_path = tmp_path / "retry_none.sqlite"
        cfg = SystemPromptConfig(db_path=str(db_path))
        db = SystemPromptDatabase(cfg)
        try:
            db.add(SystemPrompt(id="p_none", prompt_text="prompt"))
            orig_archive = db._update_archive
            calls = 0

            def fail_once(prompt: SystemPrompt, force: bool = False) -> None:
                nonlocal calls
                calls += 1
                if calls == 1:
                    raise sqlite3.OperationalError("database is locked")
                orig_archive(prompt, force=force)

            db._update_archive = fail_once  # type: ignore[method-assign]
            db.update_fitness(
                "p_none",
                percentile=0.0,
                program_id=None,
                correct=False,
                program_score=0.0,
            )

            assert calls == 2
            row = db.get("p_none")
            assert row is not None
            assert row.program_count == 1
            assert row.correct_program_count == 0
            assert row.program_ids == []
            assert row.program_scores == []
        finally:
            db.close()

    def test_update_fitness_restores_best_prompt_id_after_rollback(
        self, tmp_path: Path
    ) -> None:
        """If persisting best_prompt_id fails, rollback restores cached state so retry writes it."""
        db_path = tmp_path / "best_rollback.sqlite"
        cfg = SystemPromptConfig(db_path=str(db_path), min_programs_for_fitness=1)
        db = SystemPromptDatabase(cfg)
        try:
            db.add(SystemPrompt(id="p_first", prompt_text="first"))
            db.add(SystemPrompt(id="p_second", prompt_text="second"))
            db.update_fitness(
                "p_first", percentile=0.4, program_id="prog-1", program_score=4.0
            )
            assert db.best_prompt_id == "p_first"

            orig_meta = db._update_metadata_in_db
            meta_calls = 0

            def fail_once(key: str, value: Optional[str]) -> None:
                nonlocal meta_calls
                meta_calls += 1
                if meta_calls == 1:
                    raise sqlite3.OperationalError("database is locked")
                orig_meta(key, value)

            db._update_metadata_in_db = fail_once  # type: ignore[method-assign]
            db.update_fitness(
                "p_second", percentile=0.9, program_id="prog-2", program_score=9.0
            )

            assert meta_calls == 2
            assert db.best_prompt_id == "p_second"
            assert _stored_metadata(db_path, "best_prompt_id") == "p_second"
            second = db.get("p_second")
            assert second is not None
            assert second.program_count == 1
            assert second.program_ids == ["prog-2"]
        finally:
            db.close()

    def test_add_rolls_back_and_retries_without_integrity_error(
        self, tmp_path: Path
    ) -> None:
        db_path = tmp_path / "add_retry.sqlite"
        cfg = SystemPromptConfig(db_path=str(db_path))
        db = SystemPromptDatabase(cfg)
        try:
            db.add(SystemPrompt(id="p0", prompt_text="root", generation=0))
            orig_meta = db._update_metadata_in_db
            meta_calls = 0

            def fail_once(key: str, value: Optional[str]) -> None:
                nonlocal meta_calls
                if key == "last_generation":
                    meta_calls += 1
                    if meta_calls == 1:
                        raise sqlite3.OperationalError("database is locked")
                orig_meta(key, value)

            db._update_metadata_in_db = fail_once  # type: ignore[method-assign]
            db.add(
                SystemPrompt(
                    id="p1",
                    prompt_text="child",
                    parent_id="p0",
                    generation=1,
                    patch_type="diff",
                    fitness=0.8,
                    program_count=3,
                    correct_program_count=3,
                )
            )

            assert meta_calls == 2
            assert db.last_generation == 1
            assert db.best_prompt_id == "p1"
            assert _stored_metadata(db_path, "last_generation") == "1"
            assert _stored_metadata(db_path, "best_prompt_id") == "p1"
            assert db.get("p1") is not None
            assert {p.id for p in db.get_archive()} == {"p0", "p1"}
        finally:
            db.close()

    def test_inner_retry_bypasses_when_inside_write_transaction(
        self, tmp_path: Path
    ) -> None:
        db = SystemPromptDatabase(SystemPromptConfig(db_path=str(tmp_path / "inner.sqlite")))
        try:
            attempts = 0

            class _FakeDB:
                def __init__(self, conn: sqlite3.Connection) -> None:
                    self.conn = conn

                @prompt_db_retry(max_retries=5, initial_delay=0.0)
                def inner(self) -> None:
                    nonlocal attempts
                    attempts += 1
                    raise sqlite3.OperationalError("database is locked")

            fake = _FakeDB(db.conn)  # type: ignore[arg-type]
            with pytest.raises(sqlite3.OperationalError):
                with db._write_transaction():
                    fake.inner()

            assert attempts == 1
            assert db.conn is not None
            assert not db.conn.in_transaction
        finally:
            db.close()

    def test_get_best_prompt_persists_metadata_after_transient_error(
        self, tmp_path: Path
    ) -> None:
        db_path = tmp_path / "best_read.sqlite"
        db = SystemPromptDatabase(
            SystemPromptConfig(db_path=str(db_path), min_programs_for_fitness=1)
        )
        try:
            db.add(SystemPrompt(id="p1", prompt_text="p1"))
            db.update_fitness("p1", 0.7, program_id="prog-1", program_score=7.0)
            db._update_metadata_in_db("best_prompt_id", None)
            db.best_prompt_id = None

            orig_meta = db._update_metadata_in_db
            calls = 0

            def fail_once(key: str, value: Optional[str]) -> None:
                nonlocal calls
                calls += 1
                if calls == 1:
                    raise sqlite3.OperationalError("database is locked")
                orig_meta(key, value)

            db._update_metadata_in_db = fail_once  # type: ignore[method-assign]
            best = db.get_best_prompt()

            assert calls == 2
            assert best is not None
            assert best.id == "p1"
            assert db.best_prompt_id == "p1"
            assert _stored_metadata(db_path, "best_prompt_id") == "p1"
        finally:
            db.close()

    def test_bring_stored_fitness_to_trial_rule_is_transactional(
        self, tmp_path: Path
    ) -> None:
        db_path = tmp_path / "migrate.sqlite"
        db = SystemPromptDatabase(SystemPromptConfig(db_path=str(db_path)))
        try:
            db.add(
                SystemPrompt(
                    id="p1",
                    prompt_text="p1",
                    program_count=4,
                    correct_program_count=1,
                    total_percentile=0.8,
                    fitness=0.8,
                )
            )
            assert db._bring_stored_fitness_to_trial_rule() is True
            assert db.conn is not None
            assert not db.conn.in_transaction
            row = db.get("p1")
            assert row is not None
            assert row.fitness == pytest.approx(0.2)
        finally:
            db.close()

    def test_update_fitness_retries_under_real_sqlite_write_lock(
        self, tmp_path: Path
    ) -> None:
        db_path = tmp_path / "real_lock.sqlite"
        db = SystemPromptDatabase(SystemPromptConfig(db_path=str(db_path)))
        try:
            db.add(SystemPrompt(id="p_lock", prompt_text="locked"))
            assert db.conn is not None
            db.conn.execute("PRAGMA busy_timeout = 10;")

            # Hold a real SQLite RESERVED write lock from a second connection.
            locked = threading.Event()
            release_now = threading.Event()
            released = threading.Event()

            def hold_write_lock() -> None:
                blocker = sqlite3.connect(str(db_path), timeout=5.0)
                try:
                    blocker.execute("BEGIN IMMEDIATE")
                    locked.set()
                    release_now.wait(timeout=5.0)
                    blocker.rollback()
                finally:
                    blocker.close()
                    released.set()

            thread = threading.Thread(target=hold_write_lock)
            thread.start()
            try:
                assert locked.wait(timeout=5.0)
                sleep_calls = 0

                def release_on_first_retry(_delay: float) -> None:
                    nonlocal sleep_calls
                    sleep_calls += 1
                    release_now.set()
                    assert released.wait(timeout=5.0)

                with pytest.MonkeyPatch.context() as mp:
                    mp.setattr(
                        "shinka.database.prompt_dbase.time.sleep",
                        release_on_first_retry,
                    )
                    db.update_fitness(
                        "p_lock",
                        percentile=0.85,
                        program_id="prog-lock",
                        correct=True,
                        program_score=8.5,
                    )
            finally:
                release_now.set()
                thread.join(timeout=5.0)

            assert released.is_set()
            assert sleep_calls == 1
            row = db.get("p_lock")
            assert row is not None
            assert row.program_count == 1
            assert row.correct_program_count == 1
            assert row.program_ids == ["prog-lock"]
            assert row.program_scores == [8.5]
            assert row.fitness == pytest.approx(0.85)
        finally:
            db.close()


class TestIdempotentProgramAttribution:
    """Replaying update_fitness with the same program_id is a no-op."""

    def test_duplicate_program_id_replay_does_not_double_count_or_flip_best(
        self, tmp_path: Path
    ) -> None:
        cfg = SystemPromptConfig(
            db_path=str(tmp_path / "rank.sqlite"),
            min_programs_for_fitness=2,
        )
        db = SystemPromptDatabase(cfg)
        try:
            db.add(SystemPrompt(id="prompt_dup", prompt_text="p1"))
            db.add(SystemPrompt(id="prompt_clean", prompt_text="p2"))
            db.update_fitness("prompt_dup", 0.9, "prog-high", True, program_score=9.0)
            db.update_fitness("prompt_dup", 0.0, "prog-fail", False, program_score=0.0)
            db.update_fitness("prompt_clean", 0.55, "prog-m1", True, program_score=5.5)
            db.update_fitness("prompt_clean", 0.55, "prog-m2", True, program_score=5.5)

            best_before = db.get_best_prompt()
            assert best_before is not None
            assert best_before.id == "prompt_clean"

            # Replaying an already-attributed program_id (same or differing payload)
            # must be a complete no-op.
            db.update_fitness("prompt_dup", 0.9, "prog-high", True, program_score=9.0)
            db.update_fitness("prompt_dup", 0.0, "prog-high", False, program_score=0.0)
            db.update_fitness("prompt_dup", 1.0, "prog-fail", True, program_score=10.0)

            dup = db.get("prompt_dup")
            assert dup is not None
            assert dup.program_count == 2
            assert dup.correct_program_count == 1
            assert dup.program_ids == ["prog-high", "prog-fail"]
            assert dup.program_scores == [9.0]
            assert dup.fitness == pytest.approx(0.45)

            best_after = db.get_best_prompt()
            assert best_after is not None
            assert best_after.id == "prompt_clean"
        finally:
            db.close()

    def test_none_and_empty_program_ids_still_count_each_trial(self) -> None:
        db = SystemPromptDatabase(SystemPromptConfig(db_path=None))
        try:
            db.add(SystemPrompt(id="p1", prompt_text="p1"))
            db.update_fitness("p1", 0.8, program_id=None, correct=True, program_score=8.0)
            db.update_fitness("p1", 0.0, program_id=None, correct=False, program_score=0.0)
            db.update_fitness("p1", 0.0, program_id="", correct=False, program_score=0.0)

            row = db.get("p1")
            assert row is not None
            assert row.program_count == 3
            assert row.correct_program_count == 1
            assert row.program_ids == []
            assert row.program_scores == [8.0]
            assert row.fitness == pytest.approx(0.8 / 3)
        finally:
            db.close()


class TestRecomputeDeduplicatesProgramIds:
    """recompute_all_percentiles counts each attributed program_id once and heals legacy duplicates."""

    def test_recompute_heals_legacy_duplicate_program_ids_and_restores_best(
        self, tmp_path: Path
    ) -> None:
        cfg = SystemPromptConfig(
            db_path=str(tmp_path / "legacy_dup.sqlite"),
            min_programs_for_fitness=2,
        )
        db = SystemPromptDatabase(cfg)
        try:
            # Simulate a legacy DB that already persisted a duplicated program_id.
            db.add(
                SystemPrompt(
                    id="prompt_dup",
                    prompt_text="p1",
                    program_count=3,
                    correct_program_count=2,
                    total_percentile=1.8,
                    fitness=0.6,
                    program_scores=[9.0, 9.0],
                    program_ids=["prog-high", "prog-fail", "prog-high"],
                )
            )
            db.add(
                SystemPrompt(
                    id="prompt_clean",
                    prompt_text="p2",
                    program_count=2,
                    correct_program_count=2,
                    total_percentile=1.1,
                    fitness=0.55,
                    program_scores=[5.5, 5.5],
                    program_ids=["prog-m1", "prog-m2"],
                )
            )
            best_before = db.get_best_prompt()
            assert best_before is not None
            assert best_before.id == "prompt_dup"

            db.recompute_all_percentiles(
                [9.0, 5.5, 5.5],
                {"prog-high": 9.0, "prog-m1": 5.5, "prog-m2": 5.5},
            )

            dup = db.get("prompt_dup")
            assert dup is not None
            assert dup.program_ids == ["prog-high", "prog-fail"]
            assert dup.program_count == 2
            assert dup.correct_program_count == 1
            assert dup.program_scores == [9.0]
            assert dup.total_percentile == pytest.approx(1.0)
            assert dup.fitness == pytest.approx(0.5)

            best_after = db.get_best_prompt()
            assert best_after is not None
            assert best_after.id == "prompt_clean"
        finally:
            db.close()

    def test_recompute_preserves_anonymous_trials_when_healing_duplicates(self) -> None:
        db = SystemPromptDatabase(SystemPromptConfig(db_path=None))
        try:
            # 1 anonymous failed patch trial + 2 unique programs + 1 duplicate copy
            db.add(
                SystemPrompt(
                    id="prompt_mixed",
                    prompt_text="mixed",
                    program_count=4,
                    correct_program_count=2,
                    total_percentile=2.0,
                    fitness=0.5,
                    program_scores=[9.0, 9.0],
                    program_ids=["prog-high", "prog-fail", "prog-high"],
                )
            )
            db.add(
                SystemPrompt(
                    id="prompt_failed_only",
                    prompt_text="failed only",
                    program_count=3,
                    correct_program_count=0,
                    total_percentile=0.0,
                    fitness=0.0,
                    program_scores=[],
                    program_ids=["prog-f1", "prog-f1"],
                )
            )

            db.recompute_all_percentiles(
                [9.0, 5.0],
                {"prog-high": 9.0, "prog-other": 5.0},
            )

            mixed = db.get("prompt_mixed")
            assert mixed is not None
            assert mixed.program_ids == ["prog-high", "prog-fail"]
            assert mixed.program_count == 3  # 2 unique programs + 1 anonymous trial
            assert mixed.correct_program_count == 1
            assert mixed.program_scores == [9.0]
            assert mixed.fitness == pytest.approx(1.0 / 3)

            failed_only = db.get("prompt_failed_only")
            assert failed_only is not None
            assert failed_only.program_ids == ["prog-f1"]
            assert failed_only.program_count == 2  # 1 unique program + 1 anonymous trial
            assert failed_only.correct_program_count == 0
            assert failed_only.fitness == 0.0
        finally:
            db.close()

    def test_recompute_retries_atomically_on_best_prompt_lock(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        monkeypatch.setattr("shinka.database.prompt_dbase.time.sleep", lambda _: None)
        db_path = tmp_path / "recompute_retry.sqlite"
        db = SystemPromptDatabase(
            SystemPromptConfig(db_path=str(db_path), min_programs_for_fitness=1)
        )
        try:
            db.add(SystemPrompt(id="p1", prompt_text="p1"))
            db.add(SystemPrompt(id="p2", prompt_text="p2"))
            db.update_fitness("p1", 0.9, "prog-1", True, program_score=1.0)
            db.update_fitness("p2", 0.1, "prog-2", True, program_score=10.0)
            assert db.best_prompt_id == "p1"

            orig_best = db._update_best_prompt
            calls = 0

            def fail_once() -> None:
                nonlocal calls
                calls += 1
                if calls == 1:
                    raise sqlite3.OperationalError("database is locked")
                orig_best()

            db._update_best_prompt = fail_once  # type: ignore[method-assign]
            db.recompute_all_percentiles(
                [1.0, 10.0], {"prog-1": 1.0, "prog-2": 10.0}
            )

            assert calls == 2
            assert db.best_prompt_id == "p2"
            assert _stored_metadata(db_path, "best_prompt_id") == "p2"
            p2 = db.get("p2")
            assert p2 is not None
            assert p2.fitness == pytest.approx(1.0)
        finally:
            db.close()

    def test_recompute_keeps_healed_program_count_at_least_correct_count(self) -> None:
        """Even under a partial score map, healed program_count never drops below correct_program_count."""
        db = SystemPromptDatabase(SystemPromptConfig(db_path=None))
        try:
            db.add(
                SystemPrompt(
                    id="prompt_unmapped",
                    prompt_text="unmapped",
                    program_count=2,
                    correct_program_count=2,
                    total_percentile=1.6,
                    fitness=0.8,
                    program_scores=[8.0, 8.0],
                    program_ids=["prog-missing", "prog-missing"],
                )
            )

            db.recompute_all_percentiles(
                [10.0, 5.0],
                {"prog-other": 10.0},
            )

            row = db.get("prompt_unmapped")
            assert row is not None
            assert row.program_ids == ["prog-missing"]
            assert row.correct_program_count == 2
            assert row.program_count == 2
            assert row.program_count >= row.correct_program_count
            assert row.fitness == pytest.approx(0.8)
        finally:
            db.close()


