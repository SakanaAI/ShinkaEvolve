"""Tests for early stopping statistical methods, accuracy, and edge cases."""

import math
import subprocess
import sys

import pytest
from scipy import stats

from shinka.utils.eval_stop import (
    BayesianEarlyStop,
    ConfidenceIntervalEarlyStop,
    EarlyStopDecision,
    HybridEarlyStop,
    NoEarlyStop,
    _student_t_ppf,
    create_early_stop_method,
)


def test_eval_stop_runs_without_importing_scipy():
    """Bayesian, CI, and Hybrid checks must not pull in scipy at runtime."""
    code = (
        "import sys; "
        "from shinka.utils.eval_stop import ("
        "  BayesianEarlyStop, ConfidenceIntervalEarlyStop, HybridEarlyStop"
        "); "
        "scores = [0.1, 0.2, 0.15, 0.18, 0.12]; "
        "BayesianEarlyStop().check(scores, 0.9); "
        "ConfidenceIntervalEarlyStop().check(scores, 0.9); "
        "HybridEarlyStop().check(scores, 0.9); "
        "assert 'scipy' not in sys.modules, 'scipy was imported unexpectedly'"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


@pytest.mark.parametrize("conf", [0.80, 0.90, 0.95, 0.99, 0.999])
@pytest.mark.parametrize("df", [1, 2, 3, 5, 10, 30, 100, 1000])
def test_student_t_ppf_matches_scipy(conf: float, df: int):
    p = 1.0 - (1.0 - conf) / 2.0
    got = _student_t_ppf(p, df)
    expected = float(stats.t.ppf(p, df=df))
    assert math.isclose(got, expected, rel_tol=1e-10, abs_tol=1e-12)


def test_bayesian_early_stop_matches_scipy_normal_sf():
    method = BayesianEarlyStop(prob_cutoff=0.05, min_trials=3)
    scores = [0.12, 0.18, 0.15, 0.21, 0.14, 0.17]
    threshold = 0.50

    decision = method.check(scores, threshold)
    mean = sum(scores) / len(scores)
    se = float(stats.sem(scores))
    expected_prob = float(stats.norm.sf(threshold, loc=mean, scale=se))

    assert decision.should_stop is True
    assert decision.prediction == "fails"
    assert decision.confidence == pytest.approx(1.0 - expected_prob, abs=1e-12)
    assert decision.trials_used == len(scores)


def test_confidence_interval_early_stop_matches_scipy():
    method = ConfidenceIntervalEarlyStop(confidence=0.90, min_trials=3)
    scores = [0.82, 0.88, 0.85, 0.91, 0.86, 0.87, 0.84]
    threshold = 0.50

    decision = method.check(scores, threshold)
    mean = sum(scores) / len(scores)
    se = float(stats.sem(scores))
    t_crit = float(stats.t.ppf(0.95, df=len(scores) - 1))
    assert decision.should_stop is True
    assert decision.prediction == "beats"
    assert decision.confidence == pytest.approx(0.90)
    assert f"{mean - t_crit * se:.4f}" in (decision.reason or "")


def test_hybrid_early_stop_beats_and_fails_paths():
    method = HybridEarlyStop(prob_cutoff=0.05, ci_confidence=0.90, min_trials=3)

    low = method.check([0.10, 0.12, 0.11, 0.13], 0.90)
    assert low.should_stop is True
    assert low.prediction == "fails"

    high = method.check([0.92, 0.95, 0.91, 0.94], 0.50)
    assert high.should_stop is True
    assert high.prediction == "beats"

    mid = method.check([0.45, 0.55, 0.48, 0.52], 0.50)
    assert mid.should_stop is False
    assert mid.prediction == "uncertain"


@pytest.mark.parametrize(
    "method",
    [
        BayesianEarlyStop(min_trials=2),
        ConfidenceIntervalEarlyStop(min_trials=2),
        HybridEarlyStop(min_trials=2),
    ],
)
@pytest.mark.parametrize(
    "scores",
    [
        [0.5, float("nan"), 0.6],
        [float("nan"), float("nan"), float("nan")],
        [0.5, float("inf"), 0.6],
        [0.5, float("-inf"), 0.6],
    ],
)
def test_non_finite_scores_return_uncertain(method, scores):
    decision = method.check(scores, threshold=0.5)
    assert isinstance(decision, EarlyStopDecision)
    assert decision.should_stop is False
    assert decision.prediction == "uncertain"
    assert decision.confidence == 0.5
    assert "non-finite" in (decision.reason or "")


@pytest.mark.parametrize(
    "method",
    [
        BayesianEarlyStop(min_trials=2),
        ConfidenceIntervalEarlyStop(min_trials=2),
        HybridEarlyStop(min_trials=2),
    ],
)
@pytest.mark.parametrize("bad_threshold", [float("nan"), float("inf"), float("-inf")])
def test_non_finite_threshold_never_falsely_stops(method, bad_threshold):
    decision = method.check([0.5, 0.5, 0.5], threshold=bad_threshold)
    assert decision.should_stop is False
    assert decision.prediction == "uncertain"
    assert decision.confidence == 0.5


def test_identical_scores_and_large_offset_stability():
    for method in (
        BayesianEarlyStop(min_trials=2),
        ConfidenceIntervalEarlyStop(min_trials=3),
        HybridEarlyStop(min_trials=2),
    ):
        above = method.check([1e9 + 5.0, 1e9 + 5.0, 1e9 + 5.0], threshold=1e9 + 1.0)
        assert above.should_stop is True
        assert above.prediction == "beats"
        assert above.confidence == 1.0

        below = method.check([1e9 + 1.0, 1e9 + 1.0, 1e9 + 1.0], threshold=1e9 + 5.0)
        assert below.should_stop is True
        assert below.prediction == "fails"
        assert below.confidence == 1.0

    # Tight variance around a huge offset must still separate mean from threshold.
    offset_scores = [1e9 + 10.0, 1e9 + 10.1, 1e9 + 9.9, 1e9 + 10.05, 1e9 + 9.95]
    bayes = BayesianEarlyStop(prob_cutoff=0.05).check(offset_scores, threshold=1e9 + 1.0)
    assert bayes.should_stop is True
    assert bayes.prediction == "beats"


def test_small_sample_and_factory():
    assert create_early_stop_method("none").name == "no_early_stop"
    assert isinstance(create_early_stop_method("no_early_stop"), NoEarlyStop)
    assert isinstance(create_early_stop_method("bayesian"), BayesianEarlyStop)
    assert isinstance(create_early_stop_method("ci"), ConfidenceIntervalEarlyStop)
    assert isinstance(
        create_early_stop_method("confidence_interval"), ConfidenceIntervalEarlyStop
    )
    assert isinstance(create_early_stop_method("hybrid"), HybridEarlyStop)
    with pytest.raises(ValueError, match="Unknown early stop method"):
        create_early_stop_method("invalid")

    # min_trials=1 with a single score must not divide by zero in CI/Hybrid.
    for method in (
        ConfidenceIntervalEarlyStop(min_trials=1),
        HybridEarlyStop(min_trials=1),
    ):
        decision = method.check([0.8], threshold=0.5)
        assert decision.should_stop is False
        assert decision.prediction == "uncertain"
