"""Island samplers across score ranges: negative, mixed-sign and large."""

import sqlite3
from collections.abc import Iterator
from contextlib import closing
from typing import Optional

import numpy as np
import pytest

from shinka.database.island_sampler import (
    IslandSampler,
    ProportionalIslandSampler,
    WeightedIslandSampler,
    create_island_sampler,
)


@pytest.fixture
def conn() -> Iterator[sqlite3.Connection]:
    with closing(sqlite3.connect(":memory:")) as connection:
        connection.row_factory = sqlite3.Row
        connection.execute(
            "CREATE TABLE programs "
            "(island_idx INTEGER, combined_score REAL, correct BOOLEAN)"
        )
        yield connection


def _sampler(
    conn: sqlite3.Connection,
    strategy: str,
    best_scores: list[Optional[float]],
    counts: Optional[list[int]] = None,
) -> IslandSampler:
    """One island per score, holding `counts[i]` correct programs."""
    counts = counts or [1] * len(best_scores)
    rows = []
    for island_idx, (score, count) in enumerate(zip(best_scores, counts)):
        rows.append((island_idx, score))
        if score is not None:
            rows.extend((island_idx, score - 1.0) for _ in range(count - 1))
    conn.executemany("INSERT INTO programs VALUES (?, ?, 1)", rows)
    return create_island_sampler(conn.cursor(), conn, None, strategy)


def _probabilities(sampler: IslandSampler, num_islands: int) -> np.ndarray:
    probabilities = sampler.island_probabilities(list(range(num_islands)))  # type: ignore[attr-defined]
    assert np.all(np.isfinite(probabilities))
    assert np.all(probabilities >= 0)
    assert probabilities.sum() == pytest.approx(1.0)
    return probabilities


@pytest.mark.parametrize("strategy", ["proportional", "weighted"])
@pytest.mark.parametrize(
    "best_scores",
    [
        pytest.param([-1.0, 2.0], id="mixed-sign"),
        pytest.param([-5.0, -1.0], id="all-negative"),
        pytest.param([899.0, 900.0], id="large"),
        pytest.param([-1e6, 1e6], id="huge-range"),
        pytest.param([0.5, 2.0], id="positive"),
    ],
)
def test_better_island_is_preferred_on_any_score_range(conn, strategy, best_scores):
    sampler = _sampler(conn, strategy, best_scores)

    worse, better = _probabilities(sampler, 2)

    assert better > worse
    assert {sampler.sample_island([0, 1]) for _ in range(50)} <= {0, 1}


def test_proportional_keeps_boltzmann_probabilities(conn):
    sampler = _sampler(conn, "proportional", [1.0, 2.0, 4.0])

    expected = np.exp([1.0, 2.0, 4.0]) / np.exp([1.0, 2.0, 4.0]).sum()

    assert _probabilities(sampler, 3) == pytest.approx(expected)


def test_proportional_depends_only_on_score_differences(conn):
    small = _sampler(conn, "proportional", [1.0, 2.0])
    small_probabilities = _probabilities(small, 2)
    conn.execute("DELETE FROM programs")
    large = _sampler(conn, "proportional", [901.0, 902.0])

    assert _probabilities(large, 2) == pytest.approx(small_probabilities)


def test_weighted_keeps_fitness_over_count_for_non_negative_scores(conn):
    sampler = _sampler(conn, "weighted", [1.0, 2.0, 3.0], counts=[1, 2, 3])

    # fitness / count is 1 for every island.
    assert _probabilities(sampler, 3) == pytest.approx([1 / 3, 1 / 3, 1 / 3])


def test_weighted_never_drops_the_worst_negative_island(conn):
    sampler = _sampler(conn, "weighted", [-9.0, -3.0, -1.0])

    probabilities = _probabilities(sampler, 3)

    assert list(probabilities) == sorted(probabilities)
    assert probabilities[0] > 0
    assert probabilities[2] == pytest.approx(2 * probabilities[0])


def test_weighted_penalises_crowded_islands_with_negative_scores(conn):
    sampler = _sampler(conn, "weighted", [-2.0, -2.0], counts=[1, 4])

    sparse, crowded = _probabilities(sampler, 2)

    assert sparse == pytest.approx(4 * crowded)


@pytest.mark.parametrize("strategy", ["proportional", "weighted"])
@pytest.mark.parametrize(
    "best_scores",
    [
        pytest.param([0.0, 0.0], id="all-zero"),
        pytest.param([-3.0, -3.0], id="equal-negative"),
        pytest.param([None, None], id="unscored"),
    ],
)
def test_islands_without_a_preference_are_sampled_uniformly(
    conn, strategy, best_scores
):
    sampler = _sampler(conn, strategy, best_scores)

    assert _probabilities(sampler, 2) == pytest.approx([0.5, 0.5])


@pytest.mark.parametrize("strategy", ["proportional", "weighted"])
@pytest.mark.parametrize("scored", [[-3.0, -1.0], [2.0, 5.0]])
def test_unscored_island_is_sampled_like_the_worst_scored_one(conn, strategy, scored):
    """A missing score is not a score of 0.0, whatever the scale of the others."""
    sampler = _sampler(conn, strategy, [None, *scored])

    unscored, worst, best = _probabilities(sampler, 3)

    assert unscored == pytest.approx(worst)
    assert best > worst


@pytest.mark.parametrize(
    ("best_scores", "expected"),
    [
        pytest.param(
            [1.0, 2.0, 3.0, -1e308],
            [2 / 7, 2 / 7, 2 / 7, 1 / 7],
            id="negative-shift-overflow",
        ),
        pytest.param(
            [1.0, 2.0, 3.0, -6e307],
            [2 / 7, 2 / 7, 2 / 7, 1 / 7],
            id="negative-sum-overflow",
        ),
        pytest.param(
            [-1e308, 1e308],
            [1 / 3, 2 / 3],
            id="mixed-span-overflow",
        ),
        pytest.param(
            [5e307, 1e308, 1e308],
            [0.2, 0.4, 0.4],
            id="positive-sum-overflow",
        ),
    ],
)
def test_weighted_stays_stable_on_extreme_finite_scores(conn, best_scores, expected):
    sampler = _sampler(conn, "weighted", best_scores)

    probabilities = _probabilities(sampler, len(best_scores))

    assert probabilities == pytest.approx(expected)


def test_weighted_extreme_equal_negative_scores_still_penalise_crowded_islands(conn):
    sampler = _sampler(conn, "weighted", [-1e308, -1e308], counts=[1, 4])

    sparse, crowded = _probabilities(sampler, 2)

    assert sparse == pytest.approx(4 * crowded)


def test_weighted_scales_before_exponentiation(conn):
    _sampler(conn, "weighted", [1e-320, 2e-320])
    subnormal = WeightedIslandSampler(conn.cursor(), conn, None, fitness_weight=2.0)

    assert _probabilities(subnormal, 2) == pytest.approx([0.2, 0.8])

    conn.execute("DELETE FROM programs")
    _sampler(conn, "weighted", [-2.0, -1.0])
    steep = WeightedIslandSampler(conn.cursor(), conn, None, fitness_weight=2000.0)

    assert _probabilities(steep, 2) == pytest.approx([0.0, 1.0])


def test_weighted_handles_steep_count_weight_without_overflow(conn):
    _sampler(conn, "weighted", [1.0, 2.0], counts=[1, 4])
    steep_unequal = WeightedIslandSampler(
        conn.cursor(), conn, None, count_weight=2000.0
    )

    assert _probabilities(steep_unequal, 2) == pytest.approx([1.0, 0.0])

    conn.execute("DELETE FROM programs")
    _sampler(conn, "weighted", [1.0, 2.0], counts=[1000, 1000])
    steep_equal = WeightedIslandSampler(conn.cursor(), conn, None, count_weight=2000.0)

    assert _probabilities(steep_equal, 2) == pytest.approx([1 / 3, 2 / 3])


def test_weighted_preserves_precision_on_clustered_negative_scores(conn):
    base = -89124.91083656307
    step = np.spacing(abs(base))
    sampler = _sampler(conn, "weighted", [base, base + step, base + 2 * step])

    assert _probabilities(sampler, 3) == pytest.approx([2 / 9, 3 / 9, 4 / 9])


def test_proportional_shifts_before_temperature_scaling(conn):
    _sampler(conn, "proportional", [0.0, 1e308])
    sampler = ProportionalIslandSampler(conn.cursor(), conn, None, temperature=0.5)

    assert _probabilities(sampler, 2) == pytest.approx([0.0, 1.0])

    conn.execute("DELETE FROM programs")
    _sampler(conn, "proportional", [-1e308, 1e308])

    assert _probabilities(sampler, 2) == pytest.approx([0.0, 1.0])

    high_temp = ProportionalIslandSampler(conn.cursor(), conn, None, temperature=1e308)
    expected = np.exp([-2.0, 0.0]) / np.exp([-2.0, 0.0]).sum()

    assert _probabilities(high_temp, 2) == pytest.approx(expected)

    moderate_temp = ProportionalIslandSampler(
        conn.cursor(), conn, None, temperature=1.5
    )

    assert _probabilities(moderate_temp, 2) == pytest.approx([0.0, 1.0])
