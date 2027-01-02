"""Equivalence and regression tests for vectorized Pareto frontier detection."""

import numpy as np
import pytest

from shinka.plots.plot_pareto import get_pareto_mask


def _brute_force_pareto_mask(points: np.ndarray) -> np.ndarray:
    """Reference O(N^2) Pareto mask matching the original definition."""
    num_points = points.shape[0]
    is_pareto = np.ones(num_points, dtype=bool)
    for i in range(num_points):
        if not is_pareto[i]:
            continue
        for j in range(num_points):
            if i == j:
                continue
            if np.all(points[j] >= points[i]) and np.any(points[j] > points[i]):
                is_pareto[i] = False
                break
    return is_pareto


@pytest.mark.parametrize(
    "points",
    [
        pytest.param(np.empty((0, 2)), id="empty-2d"),
        pytest.param(np.array([[1.0, 2.0]]), id="single-point"),
        pytest.param(np.empty((4, 0)), id="zero-objectives"),
        pytest.param(
            np.array([[1.0], [2.0], [2.0], [np.nan], [0.5]]), id="1d-with-ties-and-nan"
        ),
        pytest.param(
            np.array([[np.nan, np.nan], [np.nan, 1.0]]), id="all-nan"
        ),
        pytest.param(
            np.array([[1.0, np.nan], [2.0, 3.0], [2.0, 2.0]]), id="partial-nan-2d"
        ),
        pytest.param(
            np.array([[-np.inf, -np.inf], [-np.inf, -np.inf], [-np.inf, -1.0]]),
            id="neg-inf-2d",
        ),
        pytest.param(
            np.array([[np.inf, 1.0], [np.inf, 1.0], [np.inf, 2.0], [1.0, np.inf]]),
            id="pos-inf-2d",
        ),
        pytest.param(
            np.array([[10.0, 5.0], [5.0, 5.0], [5.0, 5.0], [5.0, 4.0]]),
            id="tied-y-across-different-x",
        ),
        pytest.param(
            np.array([[5.0, 5.0], [5.0, 5.0], [5.0, 4.0], [4.0, 5.0]]),
            id="duplicate-optima-2d",
        ),
        pytest.param(
            np.array(
                [
                    [np.iinfo(np.int64).min, 1],
                    [0, 1],
                    [np.iinfo(np.int64).max, 0],
                    [np.iinfo(np.int64).min, 1],
                ],
                dtype=np.int64,
            ),
            id="int64-extremes",
        ),
        pytest.param(
            np.array(
                [
                    [np.iinfo(np.int64).min, np.iinfo(np.int64).max],
                    [np.iinfo(np.int64).min, np.iinfo(np.int64).min],
                ],
                dtype=np.int64,
            ),
            id="int64-min-tied-x",
        ),
    ],
)
def test_get_pareto_mask_matches_reference_on_edge_cases(points: np.ndarray):
    expected = _brute_force_pareto_mask(points)
    actual = get_pareto_mask(points)
    assert actual.dtype == np.bool_
    assert np.array_equal(actual, expected)


@pytest.mark.parametrize("dim", [1, 2, 3, 4, 5])
def test_get_pareto_mask_matches_reference_across_random_distributions(dim: int):
    rng = np.random.default_rng(100 + dim)
    for trial in range(12):
        n = int(rng.integers(2, 160))
        pts = rng.normal(0.0, 1.0, size=(n, dim))
        if trial % 3 == 0:
            # Quantize to create dense ties and duplicate coordinates.
            pts = np.round(pts, 1)
        if trial % 4 == 0 and n > 6:
            pts[:3] = pts[3:6]
        if trial % 5 == 0 and n > 4 and trial % 11 != 0:
            pts[0, 0] = np.nan
            pts[1, -1] = np.inf
            pts[2, 0] = -np.inf
        if trial % 7 == 0 and trial % 11 != 0:
            pts = pts.astype(np.float32)
        if trial % 11 == 0:
            pts = pts.astype(np.int64)

        expected = _brute_force_pareto_mask(pts)
        actual = get_pareto_mask(pts)
        assert np.array_equal(actual, expected), f"Mismatch for dim={dim}, trial={trial}"


def test_get_pareto_mask_matches_reference_above_nd_block_boundary():
    rng = np.random.default_rng(777)
    for dim in (3, 4):
        pts = np.round(rng.normal(0.0, 1.0, size=(420, dim)), 1)
        assert np.array_equal(get_pareto_mask(pts), _brute_force_pareto_mask(pts))

        # High-frontier case where most points survive onto the Pareto surface.
        sphere = rng.normal(0.0, 1.0, size=(350, dim))
        sphere /= np.linalg.norm(sphere, axis=1, keepdims=True)
        assert np.array_equal(get_pareto_mask(sphere), _brute_force_pareto_mask(sphere))
