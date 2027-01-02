"""Analytical Pareto selection checks and island-local database integration."""

import asyncio
import json
import logging
import threading
from collections import Counter
from contextlib import closing
from itertools import combinations

import numpy as np
import pytest
from hydra.utils import instantiate
from omegaconf import DictConfig, ListConfig, OmegaConf

from shinka.cli.run import _build_parser, _field_types, _parse_overrides
from shinka.database import (
    AsyncProgramDatabase,
    DatabaseConfig,
    Program,
    ProgramDatabase,
)
from shinka.database.parents import CombinedParentSelector, ParentSamplingStrategy
from shinka.database.pareto import (
    ParetoObjective,
    ParetoSamplingStrategy,
    ParetoSummary,
    assign_pareto_ranks,
    compute_hypervolume,
    crowding_distance,
    extract_objective_vector,
    fast_non_dominated_sort,
    front_weighted_probabilities,
    normalize_pareto_objectives,
    orient_reference_point,
    select_pareto_tournament,
    summarize_pareto_population,
)


def _config(**kwargs):
    return DatabaseConfig(parent_selection_strategy="pareto", **kwargs)


def test_defaults_and_implicit_objectives():
    config = _config(tournament_top_k=0)
    assert config.pareto_objectives is config.pareto_seed is None
    assert config.pareto_selection_mode == "tournament"
    assert config.pareto_tournament_size == 2
    assert config.pareto_front_decay == 0.5
    assert issubclass(ParetoSamplingStrategy, ParentSamplingStrategy)
    assert normalize_pareto_objectives(None, {"x": 0}) == [
        ParetoObjective("combined_score")
    ]
    criteria = {"score": 2, "loc": -0.1, "ignored": 0}
    assert normalize_pareto_objectives(None, criteria) == [
        ParetoObjective("score"),
        ParetoObjective("loc", "min"),
    ]


@pytest.mark.parametrize(
    "field,invalid",
    [
        ("pareto_tournament_size", [0, -1, True, 1.5, "3", None]),
        ("pareto_selection_mode", [None, "weighted", 1]),
        ("pareto_front_decay", [0, -1, 1.1, True, np.nan, np.inf, -np.inf, "1", None]),
        ("pareto_seed", [-1, 1.2, "0", False]),
    ],
)
def test_invalid_active_parameters(field, invalid):
    for value in invalid:
        with pytest.raises(ValueError, match=field):
            _config(**{field: value})


@pytest.mark.parametrize(
    "objectives,message",
    [
        ([], "non-empty"),
        ("score", "sequence"),
        (b"score", "sequence"),
        ({"metric": "score"}, "sequence"),
        (1, "sequence"),
        (["score"], "mapping"),
        ([{}], "metric"),
        ([{"metric": None}], "metric"),
        ([{"metric": "  "}], "metric"),
        ([{"metric": " combined_score "}], "metric"),
        ([{"metric": "public_metrics. latency"}], "metric"),
        ([{"metric": "metadata.time .ms"}], "metric"),
        ([{"metric": "metadata."}], "metric"),
        ([{"metric": "x", "direction": "higher"}], "direction"),
        ([{"metric": "x", "weight": 1}], "Unknown"),
        ([ParetoObjective("x"), {"metric": "x"}], "Duplicate"),
    ],
)
def test_invalid_objectives(objectives, message):
    with pytest.raises(ValueError, match=message):
        _config(pareto_objectives=objectives)


@pytest.mark.parametrize("value", [True, np.bool_(False), np.nan, np.inf, -np.inf, "1"])
def test_invalid_reference(value):
    with pytest.raises(ValueError, match="reference"):
        _config(pareto_objectives=[{"metric": "x", "reference": value}])


@pytest.mark.parametrize("weight", [True, "1", np.nan, np.inf])
def test_invalid_implicit_objective_weight(weight):
    with pytest.raises(ValueError, match="archive_criteria"):
        _config(archive_criteria={"x": weight})


def test_cli_json_objectives():
    args = _build_parser().parse_args(
        [
            "--task-dir",
            ".",
            "--results_dir",
            "results",
            "--num_generations",
            "1",
            "--set",
            "db.parent_selection_strategy=pareto",
            "--set",
            'db.pareto_objectives=[{"metric":"combined_score","direction":"max"},'
            '{"metric":"public_metrics.runtime","direction":"min"}]',
            "--set",
            "db.pareto_seed=7",
            "--set",
            "db.pareto_front_decay=1",
        ]
    )
    config = DatabaseConfig(**_parse_overrides(args.overrides, _field_types())["db"])
    assert config.parent_selection_strategy == "pareto"
    assert config.pareto_objectives == [
        {"metric": "combined_score", "direction": "max"},
        {"metric": "public_metrics.runtime", "direction": "min"},
    ]
    assert config.pareto_seed == 7
    assert config.pareto_front_decay == 1.0


def test_omegaconf_and_hydra_objectives():
    items = OmegaConf.create(
        [{"metric": "score"}, {"metric": "loc", "direction": "min", "reference": 5}]
    )
    assert isinstance(items, ListConfig) and isinstance(items[0], DictConfig)
    config = _config(pareto_objectives=items, pareto_seed=0)
    hydra_config = instantiate(
        OmegaConf.create(
            {
                "_target_": "shinka.database.DatabaseConfig",
                "parent_selection_strategy": "pareto",
                "pareto_objectives": items,
                "pareto_seed": 0,
            }
        )
    )
    assert config == hydra_config
    assert normalize_pareto_objectives(config.pareto_objectives) == [
        ParetoObjective("score"),
        ParetoObjective("loc", "min", 5),
    ]


@pytest.mark.parametrize("encoded", [True, False])
def test_metric_paths_flat_precedence_and_orientation(encoded):
    data = {
        "public_metrics": {"a.b": 2, "a": {"b": 9, "c": 3}, "x": 4},
        "private_metrics": {"x": 5, "y": 6, "time": {"ms": 7}},
        "metadata": {"cost": 8},
    }
    record = {k: json.dumps(v) for k, v in data.items()} if encoded else data
    objectives = [
        ParetoObjective("public_metrics.a.b"),
        ParetoObjective("public_metrics.a.c"),
        ParetoObjective("x"),
        ParetoObjective("private_metrics.x"),
        ParetoObjective("y"),
        ParetoObjective("private_metrics.time.ms", "min"),
        ParetoObjective("metadata.cost", "min"),
    ]
    vector = extract_objective_vector(record, objectives)
    assert vector.dtype == np.float64
    np.testing.assert_array_equal(vector, [2, 3, 4, 5, 6, -7, -8])


def test_program_code_metrics_and_fallbacks():
    program = Program(id="p", code="x\ny\n", combined_score=0, complexity=8)
    objectives = [
        ParetoObjective(name)
        for name in (
            "combined_score",
            "complexity",
            "loc",
            "lloc",
            "maintainability",
            "nesting",
        )
    ]
    np.testing.assert_array_equal(
        extract_objective_vector(program, objectives[:4]), [0, 8, 3, 3]
    )
    assert extract_objective_vector(program, objectives) is None
    program.metadata["code_analysis_metrics"] = {
        "cyclomatic_complexity": 1,
        "lines_of_code": 2,
        "logical_lines_of_code": 3,
        "maintainability_index": 4,
        "max_nesting_depth": 5,
    }
    np.testing.assert_array_equal(
        extract_objective_vector(program, objectives), range(6)
    )


@pytest.mark.parametrize(
    "bad", [None, True, np.bool_(True), np.nan, np.inf, -np.inf, "1", "bad", 10**400]
)
def test_any_invalid_value_excludes_record(bad):
    record = {"combined_score": 1, "public_metrics": {"x": bad}}
    objectives = [ParetoObjective("combined_score"), ParetoObjective("x")]
    assert extract_objective_vector(record, objectives) is None


@pytest.mark.parametrize("metrics", ["{", "null", "[]", {"a": 1}, {}])
def test_missing_path_or_malformed_json(metrics):
    assert (
        extract_objective_vector(
            {"metadata": metrics}, [ParetoObjective("metadata.a.b")]
        )
        is None
    )


@pytest.mark.parametrize(
    "points,expected",
    [
        (np.empty((0, 2)), []),
        ([[1]], [[0]]),
        ([[2**53], [2**53 + 1]], [[1], [0]]),
        ([[1], [3], [2], [2]], [[1], [2, 3], [0]]),
        ([[3, 3], [1, 5], [2, 2], [4, 1], [1, 1], [0, 4]], [[0, 1, 3], [2, 5], [4]]),
        ([[3, 1, 1], [2, 1, 1], [1, 3, 1], [1, 1, 3]], [[0, 2, 3], [1]]),
        ([[1, 1, 1, 2], [2, 2, 2, 1], [1, 1, 1, 1]], [[0, 1], [2]]),
        ([[1, 1]] * 4, [[0, 1, 2, 3]]),
        ([[1, 2], [1, 2], [0, 1]], [[0, 1], [2]]),
        ([[1, 3], [2, 2], [3, 1]], [[0, 1, 2]]),
        ([[2, 2], [4, 4], [1, 1], [3, 3]], [[1], [3], [0], [2]]),
    ],
)
def test_exact_fronts_and_ranks(points, expected):
    fronts = fast_non_dominated_sort(np.asarray(points))
    assert fronts == expected
    ranks = assign_pareto_ranks(fronts, len(points))
    assert ranks.dtype == np.int64 and ranks.shape == (len(points),)
    for rank, front in enumerate(expected):
        assert all(ranks[i] == rank for i in front)


@pytest.mark.parametrize("bad", [[1], [[]], [[np.nan]], [[np.inf]], [[-np.inf]]])
def test_invalid_matrices(bad):
    with pytest.raises(ValueError):
        fast_non_dominated_sort(np.array(bad))
    with pytest.raises(ValueError):
        compute_hypervolume(np.array(bad), [0])
    with pytest.raises(ValueError):
        crowding_distance(np.array(bad), [0])


@pytest.mark.parametrize("fronts", [[[0]], [[0], [0]], [[0, 1], [1]], [[0, -1]]])
def test_invalid_rank_partitions(fronts):
    with pytest.raises(ValueError, match="front"):
        assign_pareto_ranks(fronts, 2)


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_crowding_checks_only_referenced_rows_even_for_small_fronts(bad):
    values = np.array([[0], [bad], [2], [3]])
    for front in ([1], [0, 1], [2, 1, 0]):
        with pytest.raises(ValueError, match="finite"):
            crowding_distance(values, front)
    np.testing.assert_allclose(
        crowding_distance(values, [0, 2, 3]), [np.inf, 1, np.inf]
    )


def test_integer_gaps_are_preserved_above_float_precision():
    base = 2**53
    values = np.arange(base, base + 4).reshape(-1, 1)
    np.testing.assert_allclose(
        crowding_distance(values, range(4)), [np.inf, 2 / 3, 2 / 3, np.inf]
    )
    assert compute_hypervolume(values[:2], [base]) == 1
    wide = np.array([[0], [base + 1], [base], [base + 2]])
    np.testing.assert_allclose(
        crowding_distance(wide, range(4)), [np.inf, 2 / (base + 2), 1, np.inf]
    )


@pytest.mark.parametrize("size", [0, 1, 2])
def test_small_front_distances(size):
    distances = crowding_distance(np.ones((size, 2)), range(size))
    np.testing.assert_array_equal(distances, [np.inf] * size)


def test_exact_crowding_with_permuted_front_and_constant_axis():
    values = np.array([[1, 2], [0, 6], [4, 0], [2, 1]])
    front = [3, 2, 0, 1]
    expected = np.array([3 / 4 + 2 / 6, np.inf, 2 / 4 + 5 / 6, np.inf])
    np.testing.assert_allclose(crowding_distance(values, front), expected)
    # Index 0 is interior and must stay finite even on a constant third axis.
    constant = np.column_stack((values, np.ones(4)))
    np.testing.assert_allclose(crowding_distance(constant, front), expected)
    third = np.column_stack((values, [2, 0, 4, 3]))
    np.testing.assert_allclose(
        crowding_distance(third, front), expected + [0.5, 0, 0.75, 0]
    )


def test_crowding_uses_index_for_ties_and_skips_identical_axes():
    front = [3, 0, 2, 1]
    np.testing.assert_array_equal(
        crowding_distance(np.ones((4, 3)), front), np.zeros(4)
    )
    tied = np.array([[0], [0], [1], [1]])
    np.testing.assert_array_equal(
        crowding_distance(tied, front), [np.inf, np.inf, 1, 1]
    )
    extreme = np.array([[-1e308], [0], [1e308]])
    np.testing.assert_array_equal(
        crowding_distance(extreme, range(3)), [np.inf, 1, np.inf]
    )


@pytest.mark.parametrize(
    "points,reference,volume",
    [
        (np.empty((0, 2)), [0, 0], 0),
        ([[1, 0], [0, 1], [-2, 3]], [0, 0], 0),
        ([[1], [4], [2]], [-1], 5),
        ([[1, 4], [2, 3], [4, 1]], [0, 0], 4 + 3 + 2),
        ([[2, 5], [2, 5], [3, 4], [2, 3], [1, 9]], [1, 1], 4 + 3),
        ([[2, 3, 4], [4, 2, 2]], [0] * 3, 24 + 16 - 8),
        ([[3, 2, 1], [2, 1, 3], [1, 3, 2]], [0] * 3, 18 - 3 * 2 + 1),
        ([[1, 2, 3], [2, 3, 4]], [0] * 3, 24),
        ([[1, 4, 3], [3, 2, 3]], [0] * 3, 12 + 18 - 6),
        ([[2, 3, 4, 5], [3, 2, 5, 4]], [0] * 4, 120 + 120 - 64),
    ],
)
def test_exact_hypervolume(points, reference, volume):
    assert compute_hypervolume(np.asarray(points), reference) == volume


@pytest.mark.parametrize("reference", [[0], [[0, 0]], [0, np.inf], [np.nan, 0]])
def test_invalid_hypervolume_reference(reference):
    with pytest.raises(ValueError, match="reference"):
        compute_hypervolume(np.ones((2, 2)), reference)


def test_summary_reference_orientation_and_dimension_limit():
    values = np.array([[2, -2], [3, -4], [1, -5]])
    objectives = [ParetoObjective("x", reference=1), ParetoObjective("y", "min", 6)]
    np.testing.assert_array_equal(orient_reference_point(objectives), [1, -6])
    assert summarize_pareto_population(values, objectives) == ParetoSummary(3, 2, 2, 6)
    assert summarize_pareto_population(values).hypervolume is None
    objectives[1] = ParetoObjective("y")
    assert summarize_pareto_population(values, objectives).hypervolume is None
    large = np.ones((1, 7))
    with pytest.raises(ValueError, match="max_exact_dims"):
        compute_hypervolume(large, [0] * 7)
    assert compute_hypervolume(large, [0] * 7, max_exact_dims=7) == 1
    assert summarize_pareto_population(large, objectives[:1] * 7).hypervolume is None


@pytest.mark.parametrize(
    "ranks,distances,message",
    [
        ([], [], "non-empty"),
        ([0, 1], [1], "same length"),
        ([0], [[1]], "shape"),
        ([-1], [1], "ranks"),
        ([0.5], [1], "ranks"),
        ([np.nan], [1], "ranks"),
        ([0], [np.nan], "distances"),
        ([0], [-np.inf], "distances"),
    ],
)
def test_invalid_selection_arrays(ranks, distances, message):
    with pytest.raises(ValueError, match=message):
        select_pareto_tournament(np.array(ranks), np.array(distances), 1)
    with pytest.raises(ValueError, match=message):
        front_weighted_probabilities(np.array(ranks), np.array(distances), 0.5)


@pytest.mark.parametrize("size", [0, -1, 1.5, True, None])
def test_invalid_direct_tournament_size(size):
    with pytest.raises(ValueError, match="tournament_size"):
        select_pareto_tournament(np.zeros(1), np.ones(1), size)


@pytest.mark.parametrize("decay", [0, -1, 1.1, True, np.nan, np.inf, "1", None])
def test_invalid_direct_front_decay(decay):
    with pytest.raises(ValueError, match="front_decay"):
        front_weighted_probabilities(np.zeros(1), np.ones(1), decay)


@pytest.mark.parametrize(
    "size,expected",
    [(1, [1] * 8), (3, [21, 15, 10, 6, 3, 1, 0, 0]), (10, [1] + [0] * 7)],
)
def test_exact_tournament_rank_distribution(monkeypatch, size, expected):
    ranks = np.arange(8)
    counts = Counter()

    def choice(values, size=None, replace=True, p=None):
        assert p is None
        if size is not None:
            assert values == 8 and not replace and size == len(subset)
            return np.array(subset)
        assert list(values) == [min(subset)]
        return values[0]

    monkeypatch.setattr(np.random, "choice", choice)
    for subset in combinations(range(8), min(8, size)):
        counts[select_pareto_tournament(ranks, ranks.astype(float), size)] += 1
    assert [counts[i] for i in range(8)] == expected


@pytest.mark.parametrize("tie", [0, 1])
def test_crowded_comparison_breaks_exact_ties_uniformly(monkeypatch, tie):
    def choice(values, size=None, replace=True, p=None):
        assert p is None
        if size is not None:
            return np.arange(4)
        assert list(values) == [1, 2]
        return values[tie]

    monkeypatch.setattr(np.random, "choice", choice)
    ranks = np.array([0, 0, 0, 1])
    distances = np.array([1, 2, 2, np.inf])
    assert select_pareto_tournament(ranks, distances, 4) == tie + 1


@pytest.mark.parametrize("decay", [0.5, 1.0])
def test_front_weights(decay):
    ranks = np.array([0, 0, 0, 0, 1, 1, 2, 2])
    distances = np.array([0, 1, 2, np.inf, 3, 3, np.inf, np.inf])
    p = front_weighted_probabilities(ranks, distances, decay)
    weights = np.array([1, 1.5, 2, 2, decay, decay, decay**2, decay**2])
    np.testing.assert_allclose(p, weights / weights.sum())
    assert np.all(p > 0) and p.sum() == pytest.approx(1)


def test_deep_front_probabilities_stay_positive():
    p = front_weighted_probabilities(
        np.array([0, 0, 2000]), np.array([0, np.inf, 0]), 0.5
    )
    assert np.all(np.isfinite(p)) and np.all(p > 0)
    assert p[1] == 2 * p[0]


@pytest.fixture
def population():
    with closing(ProgramDatabase(_config(), embedding_model="")) as db:
        yield db


def _add(
    db, name, score, *, island=0, correct=True, archived=True, generation=0, **metrics
):
    # Control island and archive membership independently of archive maintenance.
    db._insert_program(
        Program(
            id=name,
            code="pass",
            combined_score=score,
            generation=generation,
            island_idx=island,
            correct=correct,
            public_metrics=metrics,
        )
    )
    if archived:
        with db.conn:
            db.conn.execute("INSERT INTO archive VALUES (?)", (name,))


def _selector(db, **kwargs):
    return CombinedParentSelector(db.cursor, db.conn, _config(**kwargs), db.get)


@pytest.mark.parametrize("archived", [True, False])
def test_island_archive_priority_and_fallback(population, archived):
    _add(population, "local", 1, archived=archived)
    _add(population, "foreign", 20, island=1)
    _add(population, "other", 10, archived=False)
    selector = _selector(population, pareto_tournament_size=10)
    assert selector.sample_parent(0).id == ("local" if archived else "other")
    assert selector.sample_parent(1).id == "foreign"
    assert selector.sample_parent(None).id == "foreign"


@pytest.mark.parametrize("mode", ["tournament", "front_weighted"])
def test_ineligible_archive_and_strict_json_diagnostics(population, mode, caplog):
    _add(population, "broken", 10, correct=False, cost=0)
    _add(population, "missing", 20)
    for i, cost in enumerate([np.nan, np.inf, -np.inf, True, None]):
        _add(population, f"bad{i}", 30, cost=cost)
    _add(population, "valid", 2, cost=3, archived=False)
    _add(population, "foreign", 40, cost=1, island=1)
    config = _config(
        pareto_selection_mode=mode,
        pareto_objectives=[
            {"metric": "combined_score", "reference": 0},
            {"metric": "cost", "direction": "min", "reference": 5},
        ],
    )
    strategy = ParetoSamplingStrategy(
        population.cursor, population.conn, config, population.get, island_idx=0
    )
    with caplog.at_level(logging.INFO, logger="shinka.database.pareto"):
        assert strategy.sample_parent().id == "valid"
    (message,) = [
        r.message for r in caplog.records if r.name == "shinka.database.pareto"
    ]
    assert message.startswith("Pareto sampling: ")
    assert json.loads(message.removeprefix("Pareto sampling: ")) == {
        "island": 0,
        "mode": mode,
        "pool_size": 1,
        "front_size": 1,
        "num_fronts": 1,
        "hypervolume": 4,
        "winner": "valid",
        "winner_rank": 0,
        "winner_crowding": None,
    }


def test_unrepresentable_volume_does_not_break_sampling(population, caplog):
    _add(population, "large", 1e200, x=1e200)
    objectives = [{"metric": name, "reference": 0} for name in ("combined_score", "x")]
    with caplog.at_level(logging.INFO, logger="shinka.database.pareto"):
        assert (
            _selector(population, pareto_objectives=objectives).sample_parent(0).id
            == "large"
        )
    assert '"hypervolume": null' in caplog.text


def test_no_eligible_candidates_and_island_fix_mode(population):
    selector = _selector(population)
    _add(population, "foreign", 10, island=1)
    _add(population, "broken", 1, correct=False)
    with pytest.raises(
        ValueError, match="No correct, finite-objective Pareto candidates in island 0"
    ):
        selector.sample_parent(0)
    parent, needs_fix = selector.sample_parent_with_fix_mode(0)
    assert parent.id == "broken" and needs_fix is True
    _add(population, "invalid", np.inf)
    with pytest.raises(ValueError, match="finite-objective"):
        selector.sample_parent_with_fix_mode(0)


def test_front_weighted_dispatch_uses_rank_and_stable_id_order(population, monkeypatch):
    for name, score in [("c", 3), ("a", 1), ("b", 2)]:
        _add(population, name, score)

    def choice(n, p):
        assert n == 3
        np.testing.assert_allclose(p, np.array([1, 2, 4]) / 7)
        return 1

    monkeypatch.setattr(np.random, "choice", choice)
    selector = _selector(population, pareto_selection_mode="front_weighted")
    assert selector.sample_parent(0).id == "b"


def test_missing_winner_does_not_bypass_eligibility(population):
    _add(population, "valid", 1, x=1)
    _add(population, "missing", 2)
    selector = CombinedParentSelector(
        population.cursor,
        population.conn,
        _config(pareto_objectives=[{"metric": "x"}]),
        lambda key: None if key == "valid" else population.get(key),
        best_program_id="missing",
    )
    with pytest.raises(ValueError, match="no longer available"):
        selector.sample_parent(0)


def _seeded_database(mode, path=None):
    config = _config(
        db_path=path,
        num_islands=1,
        num_archive_inspirations=0,
        num_top_k_inspirations=0,
        pareto_selection_mode=mode,
        pareto_seed=42,
        pareto_objectives=[{"metric": "x"}],
    )
    db = ProgramDatabase(config, embedding_model="")
    for i in range(4):
        db.add(
            Program(
                id=f"p{i}",
                code="pass",
                generation=i,
                correct=True,
                combined_score=i,
                public_metrics={"x": 3 - i},
            )
        )
    return db


@pytest.mark.parametrize("mode", ["tournament", "front_weighted"])
def test_seeded_streams_advance_across_selectors_and_database_calls(mode):
    with (
        closing(_seeded_database(mode)) as db,
        closing(_seeded_database(mode)) as other,
    ):
        first = CombinedParentSelector(db.cursor, db.conn, db.config, db.get)
        second = CombinedParentSelector(db.cursor, db.conn, db.config, db.get)
        direct = ParetoSamplingStrategy(
            db.cursor, db.conn, db.config, db.get, island_idx=0
        )
        expected = [first.sample_parent(0).id for _ in range(12)]
        assert len(set(expected)) > 1
        assert expected == [direct.sample_parent().id for _ in expected]
        assert expected == [second.sample_parent(0).id for _ in expected]
        assert expected == [db.sample()[0].id for _ in expected]
        assert expected == [other.sample_with_fix_mode()[0].id for _ in expected]


def test_async_worker_connections_share_advancing_seed(tmp_path):
    with closing(
        _seeded_database("tournament", str(tmp_path / "programs.sqlite"))
    ) as db:
        selector = CombinedParentSelector(db.cursor, db.conn, db.config, db.get)
        expected = [selector.sample_parent(0).id for _ in range(8)]
        assert len(set(expected)) > 1 and "p3" not in expected

        async def run():
            worker = AsyncProgramDatabase(db, max_workers=2)
            try:
                for i in range(0, len(expected), 2):
                    assert (await worker.sample_async())[0].id == expected[i]
                    parent, _, _, needs_fix = await worker.sample_with_fix_mode_async()
                    assert parent.id == expected[i + 1] and needs_fix is False
            finally:
                await worker.close_async()

        asyncio.run(run())


@pytest.mark.parametrize("mode", ["tournament", "front_weighted"])
def test_concurrent_workers_share_one_seeded_stream(tmp_path, monkeypatch, mode):
    with closing(_seeded_database(mode, str(tmp_path / "programs.sqlite"))) as db:
        # Ties force the tournament to consume randomness on both draws.
        with db.conn:
            db.conn.execute("""UPDATE programs SET public_metrics = '{"x": 1}'""")
        serial = CombinedParentSelector(db.cursor, db.conn, db.config, db.get)
        expected = Counter(serial.sample_parent(0).id for _ in range(24))
        assert db._pareto_rng_lock is None
        generator = db._pareto_rng
        threads = set()

        class CheckedGenerator:
            def choice(self, *args, **kwargs):
                assert db._pareto_rng_lock.locked()
                threads.add(threading.get_ident())
                return generator.choice(*args, **kwargs)

        monkeypatch.setattr(db, "_pareto_rng", CheckedGenerator())
        barrier = threading.Barrier(4, timeout=10)
        sample = ParetoSamplingStrategy.sample_parent

        def concurrent_sample(strategy):
            barrier.wait()
            return sample(strategy)

        monkeypatch.setattr(ParetoSamplingStrategy, "sample_parent", concurrent_sample)

        async def run():
            worker = AsyncProgramDatabase(db, max_workers=4)
            try:
                return await asyncio.gather(
                    *(
                        worker.sample_async()
                        if i % 2
                        else worker.sample_with_fix_mode_async()
                        for i in range(24)
                    )
                )
            finally:
                await worker.close_async()

        results = asyncio.run(run())
        assert len(threads) == 4
        assert all(
            result[0].correct and result[0].island_idx == 0 for result in results
        )
        assert all(result[3] is False for result in results[::2])
        # Worker completion order can vary, but every draw must be accounted for.
        assert Counter(result[0].id for result in results) == expected


@pytest.mark.parametrize(
    "strategy",
    ["weighted", "power_law", "beam_search", "best_of_n", "sequential", "tournament"],
)
def test_legacy_strategies_ignore_inactive_pareto_settings(strategy, monkeypatch):
    config = DatabaseConfig(
        parent_selection_strategy=strategy,
        pareto_objectives=[],
        pareto_seed=-1,
        pareto_front_decay=False,
        pareto_tournament_size=0,
        pareto_selection_mode="invalid",
    )
    with closing(ProgramDatabase(config, embedding_model="")) as db:
        _add(db, "local", 1)
        _add(db, "best", 3, generation=1)
        _add(db, "new", 2, generation=2)
        _add(db, "foreign", 10, island=1)

        def sample(settings):
            monkeypatch.setattr(np.random, "choice", np.random.default_rng(42).choice)
            selector = CombinedParentSelector(
                db.cursor,
                db.conn,
                settings,
                db.get,
                get_best_program_func=db.get_best_program,
            )
            return [selector.sample_parent(0).id for _ in range(8)]

        baseline = sample(DatabaseConfig(parent_selection_strategy=strategy))
        assert "foreign" not in baseline
        assert sample(config) == baseline
