"""Island-local NSGA-II parent selection and exact Pareto diagnostics."""

from __future__ import annotations

import json
import logging
import math
import sqlite3
from _thread import LockType
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from numbers import Real
from typing import TYPE_CHECKING, Any, Optional

import numpy as np

from .parents import ParentSamplingStrategy

if TYPE_CHECKING:
    from .dbase import DatabaseConfig, Program

logger = logging.getLogger(__name__)

_METRIC_FIELDS = ("public_metrics", "private_metrics", "metadata")
_CODE_METRICS = {
    "complexity": "cyclomatic_complexity",
    "loc": "lines_of_code",
    "lloc": "logical_lines_of_code",
    "maintainability": "maintainability_index",
    "nesting": "max_nesting_depth",
}


def _finite_real(value: Any) -> bool:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


@dataclass(frozen=True)
class ParetoObjective:
    """A metric and its optimization direction, in the evaluator's units."""

    metric: str
    direction: str = "max"
    reference: Optional[float] = None

    def __post_init__(self) -> None:
        if not isinstance(self.metric, str) or any(
            not part or part != part.strip() for part in self.metric.split(".")
        ):
            raise ValueError(
                "Pareto metric path segments must be non-empty and have no "
                "leading or trailing whitespace"
            )
        if not isinstance(self.direction, str) or self.direction not in ("max", "min"):
            raise ValueError("Pareto direction must be 'max' or 'min'")
        if self.reference is not None and not _finite_real(self.reference):
            raise ValueError("Pareto reference must be a finite real number")


def normalize_pareto_objectives(
    objectives: Optional[Sequence[ParetoObjective | Mapping[str, Any]]],
    archive_criteria: Optional[Mapping[str, float]] = None,
) -> list[ParetoObjective]:
    """Use only the signs of archive weights when objectives are implicit."""
    if objectives is None:
        implicit = []
        for metric, weight in (archive_criteria or {}).items():
            if not _finite_real(weight):
                raise ValueError(
                    "Pareto archive_criteria weights must be finite numbers"
                )
            if weight != 0:
                implicit.append(ParetoObjective(metric, "max" if weight > 0 else "min"))
        return implicit or [ParetoObjective("combined_score")]

    if (
        not isinstance(objectives, Sequence)
        or isinstance(objectives, (str, bytes, Mapping))
        or not objectives
    ):
        raise ValueError("pareto_objectives must be a non-empty sequence")

    result = []
    seen = set()
    for item in objectives:
        if isinstance(item, Mapping):
            unknown = set(item) - {"metric", "direction", "reference"}
            if unknown:
                raise ValueError(f"Unknown Pareto objective keys: {unknown}")
            if "metric" not in item:
                raise ValueError("Each Pareto objective requires a metric")
            item = ParetoObjective(**item)
        if not isinstance(item, ParetoObjective):
            raise ValueError("Expected a ParetoObjective or a mapping")
        if item.metric in seen:
            raise ValueError(f"Duplicate Pareto metric: {item.metric}")
        seen.add(item.metric)
        result.append(item)
    return result


def _metric_value(data: dict[str, Any], metric: str) -> Any:
    def metrics(field: str) -> Mapping[str, Any]:
        # Decode each requested column at most once per candidate.
        value = data.get(field)
        if isinstance(value, str):
            value = data[field] = json.loads(value)
        return value if isinstance(value, Mapping) else {}

    if metric == "combined_score":
        return data.get(metric)

    field, dot, key = metric.partition(".")
    if dot and field in _METRIC_FIELDS:
        value: Any = metrics(field)
        if key in value:
            return value[key]
        for part in key.split("."):
            if not isinstance(value, Mapping):
                return None
            value = value.get(part)
        return value

    if metric in _CODE_METRICS:
        analysis = metrics("metadata").get("code_analysis_metrics")
        key = _CODE_METRICS[metric]
        if isinstance(analysis, Mapping) and key in analysis:
            return analysis[key]
        if metric == "complexity":
            return data.get("complexity")
        code = data.get("code")
        if metric in ("loc", "lloc") and isinstance(code, str) and code:
            return code.count("\n") + 1
        return None

    public = metrics("public_metrics")
    return (
        public[metric] if metric in public else metrics("private_metrics").get(metric)
    )


def extract_objective_vector(
    record: Program | Mapping[str, Any] | sqlite3.Row,
    objectives: Sequence[ParetoObjective],
) -> Optional[np.ndarray]:
    """Orient all metrics for maximization, excluding incomplete candidates."""
    data = (
        dict(record)
        if isinstance(record, (Mapping, sqlite3.Row))
        else vars(record).copy()
    )
    values: np.ndarray = np.empty(len(objectives), dtype=np.float64)
    for i, objective in enumerate(objectives):
        try:
            value = _metric_value(data, objective.metric)
        except json.JSONDecodeError:
            return None
        if not _finite_real(value):
            return None
        values[i] = float(value) if objective.direction == "max" else -float(value)
    return values


def _matrix(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values)
    if (
        values.ndim != 2
        or not values.shape[1]
        or values.dtype.kind not in "iuf"
        or not np.isfinite(values).all()
    ):
        raise ValueError("Expected a finite 2D array with at least one objective")
    return values


def fast_non_dominated_sort(values: np.ndarray) -> list[list[int]]:
    """Peel successive fronts by removing each front's dominance counts."""
    values = _matrix(values)
    # Compare one axis at a time to keep temporary storage quadratic in N.
    dominates: np.ndarray = np.ones((len(values), len(values)), dtype=bool)
    for axis in values.T:
        dominates &= axis[:, None] >= axis
    dominates &= ~dominates.T  # Exclude self-comparisons and identical vectors.

    counts = dominates.sum(axis=0)
    fronts = []
    front = np.flatnonzero(counts == 0)
    while front.size:
        fronts.append(front.tolist())
        counts[front] = -1
        counts -= dominates[front].sum(axis=0)
        front = np.flatnonzero(counts == 0)
    return fronts


def _front_indices(front: Sequence[int], n: int) -> np.ndarray:
    indices = np.asarray(front, dtype=np.intp if not len(front) else None)
    if (
        indices.ndim != 1
        or indices.dtype.kind not in "iu"
        or np.any(indices < 0)
        or np.any(indices >= n)
    ):
        raise ValueError("Expected a front of valid row indices")
    return indices


def assign_pareto_ranks(fronts: Sequence[Sequence[int]], n: int) -> np.ndarray:
    ranks: np.ndarray = np.full(n, -1, dtype=np.int64)
    for rank, front in enumerate(fronts):
        ranks[_front_indices(front, n)] = rank
    if sum(map(len, fronts)) != n or np.any(ranks < 0):
        raise ValueError("Pareto fronts must cover each row exactly once")
    return ranks


def crowding_distance(values: np.ndarray, front: Sequence[int]) -> np.ndarray:
    """Return normalized neighbor gaps in the supplied front's order."""
    values = np.asarray(values)
    if values.ndim != 2:
        raise ValueError("Expected a 2D array of objective values")
    indices = _front_indices(front, len(values))
    points = _matrix(values[indices])
    if len(front) <= 2:
        return np.full(len(front), np.inf)
    if points.dtype.kind == "f":
        points = points.astype(np.float64, copy=False)
    distances = np.zeros(len(front))
    for axis in points.T:
        order = np.lexsort((indices, axis))
        ordered = axis[order]
        if axis.dtype.kind in "iu":
            # Python integers preserve small gaps and spans beyond int64.
            ordered = ordered.astype(object)
            span = float(ordered[-1] - ordered[0])
        else:
            span = float(ordered[-1]) - float(ordered[0])
        if span <= 0:
            continue
        if math.isinf(span):  # Opposite finite extremes can overflow subtraction.
            ordered = ordered / 2
            span = ordered[-1] - ordered[0]
        distances[order[[0, -1]]] = np.inf
        gaps = np.asarray(ordered[2:] - ordered[:-2], dtype=np.float64)
        distances[order[1:-1]] += gaps / span
    return distances


def _slice_volume(points: np.ndarray, ref: np.ndarray) -> float:
    if len(ref) == 2:
        # The running upper envelope drops dominated points, including ties.
        x, y = points[np.argsort(points[:, 0])[::-1]].T
        widths = -np.diff(x, append=ref[0])
        return float(widths @ (np.maximum.accumulate(y) - ref[1]))

    # Each slab contains the projections of all boxes reaching its upper edge.
    points = points[np.argsort(points[:, -1])[::-1]]
    heights = -np.diff(points[:, -1], append=ref[-1])
    return sum(
        float(heights[i]) * _slice_volume(points[: i + 1, :-1], ref[:-1])
        for i in np.flatnonzero(heights)
    )


def compute_hypervolume(
    values: np.ndarray,
    reference: Sequence[float] | np.ndarray,
    *,
    max_exact_dims: int = 6,
) -> float:
    """Exact volume of the union of maximization boxes above reference."""
    values = _matrix(values)
    dims = values.shape[1]
    if dims > max_exact_dims:
        raise ValueError(f"Hypervolume exceeds max_exact_dims={max_exact_dims}")
    ref = np.asarray(reference)
    if (
        ref.shape != (dims,)
        or ref.dtype.kind not in "iuf"
        or not np.isfinite(ref).all()
    ):
        raise ValueError(f"Expected a finite reference of length {dims}")
    if values.dtype.kind in "iu" and ref.dtype.kind in "iu":
        # Translate before conversion to preserve widths near large references.
        values = values.astype(object) - ref.astype(object)
        ref = np.zeros(dims)
    ref = ref.astype(np.float64, copy=False)
    values = values.astype(np.float64, copy=False)
    points = values[np.all(values > ref, axis=1)]
    if not len(points):
        return 0.0
    if dims == 1:
        return float(points[:, 0].max() - ref[0])
    points = np.unique(points, axis=0)
    if dims > 2:
        points = points[fast_non_dominated_sort(points)[0]]
    return _slice_volume(points, ref)


def orient_reference_point(
    objectives: Sequence[ParetoObjective],
) -> Optional[np.ndarray]:
    if any(obj.reference is None for obj in objectives):
        return None
    return np.array([obj.reference for obj in objectives], dtype=np.float64) * [
        1 if obj.direction == "max" else -1 for obj in objectives
    ]


@dataclass(frozen=True)
class ParetoSummary:
    pool_size: int
    front_size: int
    num_fronts: int
    hypervolume: Optional[float]


def summarize_pareto_population(
    values: np.ndarray,
    objectives: Optional[Sequence[ParetoObjective]] = None,
    fronts: Optional[Sequence[Sequence[int]]] = None,
) -> ParetoSummary:
    if fronts is None:
        fronts = fast_non_dominated_sort(values)
    first = list(fronts[0]) if fronts else []
    volume = None
    if objectives and values.shape[1] <= 6:
        ref = orient_reference_point(objectives)
        if ref is not None:
            # Even finite coordinates can produce a volume beyond float64.
            with np.errstate(over="ignore", invalid="ignore"):
                volume = compute_hypervolume(values[first], ref)
            if not math.isfinite(volume):
                volume = None
    return ParetoSummary(len(values), len(first), len(fronts), volume)


def validate_tournament_size(size: int) -> None:
    if type(size) is not int or size <= 0:
        raise ValueError("pareto_tournament_size must be a positive integer")


def validate_front_decay(decay: float) -> None:
    if not _finite_real(decay) or not 0 < decay <= 1:
        raise ValueError("pareto_front_decay must be in (0, 1]")


def _selection_arrays(
    ranks: np.ndarray, distances: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    ranks, distances = np.asarray(ranks), np.asarray(distances)
    if ranks.ndim != 1 or not ranks.size:
        raise ValueError("ranks must be a non-empty 1D array")
    if ranks.shape != distances.shape:
        raise ValueError("ranks and distances must have the same length and shape")
    if (
        ranks.dtype.kind not in "iuf"
        or not np.isfinite(ranks).all()
        or (ranks < 0).any()
        or (ranks.dtype.kind == "f" and (ranks != np.floor(ranks)).any())
    ):
        raise ValueError("ranks must be finite non-negative integers")
    # Positive infinity represents boundary points on a front.
    if distances.dtype.kind not in "iuf" or not (distances >= 0).all():
        raise ValueError("distances must be non-negative and cannot contain NaN")
    return ranks, distances


def select_pareto_tournament(
    ranks: np.ndarray,
    distances: np.ndarray,
    tournament_size: int,
    rng: Optional[np.random.Generator] = None,
) -> int:
    """Draw distinct contestants and break exact crowded-comparison ties uniformly."""
    validate_tournament_size(tournament_size)
    ranks, distances = _selection_arrays(ranks, distances)
    random = np.random if rng is None else rng
    draws = min(tournament_size, len(ranks))
    indices = random.choice(len(ranks), size=draws, replace=False)
    best = indices[ranks[indices] == ranks[indices].min()]
    winners = best[distances[best] == distances[best].max()]
    return int(random.choice(winners))


def front_weighted_probabilities(
    ranks: np.ndarray, distances: np.ndarray, front_decay: float
) -> np.ndarray:
    """Weight each member by front rank and relative crowding in that front."""
    validate_front_decay(front_decay)
    ranks, distances = _selection_arrays(ranks, distances)
    weights = np.power(float(front_decay), ranks, dtype=np.float64)
    for rank in np.unique(ranks):
        mask = ranks == rank
        gaps = distances[mask]
        if gaps.min() == gaps.max():
            continue
        finite = np.isfinite(gaps)
        scale = gaps[finite].max()
        diversity = np.ones(len(gaps))
        diversity[finite] = gaps[finite] / scale if scale > 0 else 0
        weights[mask] *= 1 + diversity
    # Deep fronts can underflow even for a valid decay.
    weights = np.maximum(weights, np.finfo(float).tiny)
    return weights / weights.sum()


class ParetoSamplingStrategy(ParentSamplingStrategy):
    """Prefer complete, correct archive members in the selected island."""

    def __init__(
        self,
        cursor: sqlite3.Cursor,
        conn: sqlite3.Connection,
        config: DatabaseConfig,
        get_program_func: Callable[[str], Optional[Program]],
        best_program_id: Optional[str] = None,
        island_idx: Optional[int] = None,
        rng: Optional[np.random.Generator] = None,
        rng_lock: Optional[LockType] = None,
    ) -> None:
        super().__init__(
            cursor, conn, config, get_program_func, best_program_id, island_idx
        )
        self.rng = rng
        self._rng_lock = rng_lock
        if rng is None and config.pareto_seed is not None:
            self.rng = np.random.default_rng(config.pareto_seed)
        self.objectives = normalize_pareto_objectives(
            config.pareto_objectives, config.archive_criteria
        )

    def _candidates(self, archived: bool) -> list[tuple[str, np.ndarray]]:
        join = "JOIN archive a ON a.program_id = p.id" if archived else ""
        island_clause = "AND p.island_idx = ?" if self.island_idx is not None else ""
        self.cursor.execute(
            f"""SELECT p.id, p.combined_score, p.public_metrics, p.private_metrics,
                       p.metadata, p.complexity, p.code
                FROM programs p {join}
                WHERE p.correct = 1 {island_clause}
                ORDER BY p.id ASC""",
            (self.island_idx,) if self.island_idx is not None else (),
        )
        candidates = []
        for row in self.cursor:
            vector = extract_objective_vector(row, self.objectives)
            if vector is not None:
                candidates.append((row["id"], vector))
        return candidates

    def _draw_winner(
        self,
        ranks: np.ndarray,
        distances: np.ndarray,
        probabilities: Optional[np.ndarray],
    ) -> int:
        if probabilities is None:
            return select_pareto_tournament(
                ranks, distances, self.config.pareto_tournament_size, self.rng
            )
        random = np.random if self.rng is None else self.rng
        return int(random.choice(len(ranks), p=probabilities))

    def sample_parent(self) -> Program:
        candidates = self._candidates(archived=True)
        if not candidates:
            candidates = self._candidates(archived=False)
        if not candidates:
            raise ValueError(
                f"No correct, finite-objective Pareto candidates in island {self.island_idx}"
            )

        ids, vectors = zip(*candidates)
        values = np.stack(vectors)
        fronts = fast_non_dominated_sort(values)
        ranks = assign_pareto_ranks(fronts, len(ids))
        distances = np.empty(len(ids))
        for front in fronts:
            distances[front] = crowding_distance(values, front)

        mode = self.config.pareto_selection_mode
        probabilities = None
        if mode == "front_weighted":
            probabilities = front_weighted_probabilities(
                ranks, distances, self.config.pareto_front_decay
            )
        if self._rng_lock is None:
            winner = self._draw_winner(ranks, distances, probabilities)
        else:
            # Keep contestant selection and tie-breaking on one uninterrupted stream.
            with self._rng_lock:
                winner = self._draw_winner(ranks, distances, probabilities)

        parent = self.get_program(ids[winner])
        if parent is None:
            # A generic fallback could select a program missing required metrics.
            raise ValueError(f"Pareto winner {ids[winner]} is no longer available")
        if not logger.isEnabledFor(logging.INFO):
            return parent

        summary = summarize_pareto_population(values, self.objectives, fronts)
        crowding = float(distances[winner])
        logger.info(
            "Pareto sampling: %s",
            json.dumps(
                {
                    "island": self.island_idx,
                    "mode": mode,
                    **asdict(summary),
                    "winner": ids[winner],
                    "winner_rank": int(ranks[winner]),
                    "winner_crowding": crowding if math.isfinite(crowding) else None,
                },
                allow_nan=False,
            ),
        )
        return parent
