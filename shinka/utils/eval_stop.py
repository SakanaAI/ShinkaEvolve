"""
Early stopping methods for stochastic program evaluation.

These methods allow stopping evaluation early when we're confident that
the program's mean score won't beat (or will beat) a target threshold.
"""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass
from typing import List, Optional, Literal, Sequence
from abc import ABC, abstractmethod

_INV_SQRT2 = 1.0 / math.sqrt(2.0)


def _normal_sf(z: float) -> float:
    """Standard normal survival function P(Z > z) = 0.5 * erfc(z / sqrt(2))."""
    return 0.5 * math.erfc(z * _INV_SQRT2)


def _sample_mean_and_se(scores: Sequence[float]) -> tuple[float, float]:
    """Compute sample mean and standard error of the mean without SciPy overhead.

    Uses exact compensated summation (`math.fsum`) for the mean and a two-pass
    centered sum of squares to prevent catastrophic cancellation on large
    offsets. For small/medium trial counts (`n < 512`), a pure-Python loop
    avoids NumPy array allocation; for large `n`, defers to NumPy's C loop.
    """
    n = len(scores)
    mean = math.fsum(scores) / n
    if n <= 1:
        return mean, 1.0
    if n >= 512:
        import numpy as np

        arr = np.asarray(scores, dtype=float)
        variance = float(arr.var(ddof=1))
    else:
        sq_sum = 0.0
        for x in scores:
            dx = x - mean
            sq_sum += dx * dx
        variance = sq_sum / (n - 1)
    se = math.sqrt(variance / n) if variance > 0.0 else 0.0
    return mean, se


def _betacf(a: float, b: float, x: float) -> float:
    """Evaluate continued fraction for regularized incomplete beta I_x(a, b)."""
    max_iter = 200
    eps = 3.0e-15
    fpmin = 1.0e-300
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def _betainc(a: float, b: float, x: float) -> float:
    """Regularized incomplete beta function I_x(a, b)."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log(1.0 - x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def _student_t_ppf(p: float, df: int) -> float:
    """Compute Student's t quantile t_p with `df >= 1` using pure stdlib math."""
    if p == 0.5:
        return 0.0
    if p < 0.5:
        return -_student_t_ppf(1.0 - p, df)
    if df == 1:
        return math.tan(math.pi * (p - 0.5))
    if df == 2:
        q = 2.0 * p - 1.0
        return q / math.sqrt(2.0 * p * (1.0 - p))

    target_tail = 1.0 - p
    # Cornish-Fisher warm start from an upper-tail normal estimate.
    z = math.sqrt(-2.0 * math.log(2.0 * target_tail))
    t = z + (z * z * z + z) / (4.0 * df)

    lo = 0.0
    hi = max(1.0, t * 2.0)
    while 0.5 * _betainc(0.5 * df, 0.5, df / (df + hi * hi)) > target_tail:
        lo = hi
        hi *= 2.0
    if not (lo < t < hi):
        t = 0.5 * (lo + hi)

    log_norm = (
        math.lgamma(0.5 * (df + 1))
        - math.lgamma(0.5 * df)
        - 0.5 * math.log(df * math.pi)
    )
    half_df = 0.5 * df
    half_df_p1 = 0.5 * (df + 1)
    inv_df = 1.0 / df

    for _ in range(40):
        tail = 0.5 * _betainc(half_df, 0.5, df / (df + t * t))
        err = tail - target_tail
        if err > 0.0:
            lo = t
        else:
            hi = t
        if abs(err) <= 1e-15 * target_tail or (hi - lo) <= 1e-15 * max(1.0, t):
            break
        pdf = math.exp(log_norm - half_df_p1 * math.log1p(t * t * inv_df))
        if pdf > 0.0:
            cand = t + err / pdf
            if lo < cand < hi:
                t = cand
                continue
        t = 0.5 * (lo + hi)
    return t


@functools.cache
def _t_critical(confidence: float, df: int) -> float:
    """Two-sided Student-t critical value t_{1 - alpha/2, df}, cached by (confidence, df)."""
    alpha = 1.0 - confidence
    return _student_t_ppf(1.0 - alpha / 2.0, df=df)


@dataclass
class EarlyStopDecision:
    """Result of an early stopping check."""

    should_stop: bool
    prediction: Literal["beats", "fails", "uncertain"]
    confidence: float  # probability or confidence level
    trials_used: int
    reason: Optional[str] = None


class EarlyStopMethod(ABC):
    """Base class for early stopping methods."""

    @abstractmethod
    def check(self, scores: List[float], threshold: float) -> EarlyStopDecision:
        """
        Check if we should stop evaluation early.

        Args:
            scores: List of scores observed so far.
            threshold: Target threshold to beat.

        Returns:
            EarlyStopDecision with stop decision and metadata.
        """
        pass

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable name for this method."""
        pass

    def reset(self) -> None:
        """Reset any internal state (called at start of new evaluation)."""
        pass


class NoEarlyStop(EarlyStopMethod):
    """Baseline: never stop early, always run all trials."""

    @property
    def name(self) -> str:
        return "no_early_stop"

    def check(self, scores: List[float], threshold: float) -> EarlyStopDecision:
        return EarlyStopDecision(
            should_stop=False,
            prediction="uncertain",
            confidence=0.5,
            trials_used=len(scores),
            reason="early stopping disabled",
        )


class BayesianEarlyStop(EarlyStopMethod):
    """
    Bayesian early stopping using Normal model.

    Computes P(μ > threshold | data) and stops if this probability
    is below `prob_cutoff` (fails) or above `1 - prob_cutoff` (beats).
    """

    def __init__(self, prob_cutoff: float = 0.05, min_trials: int = 2):
        """
        Args:
            prob_cutoff: Stop if P(beats) < cutoff or P(beats) > 1-cutoff.
            min_trials: Minimum trials before considering early stop.
        """
        self.prob_cutoff = prob_cutoff
        self.min_trials = min_trials

    @property
    def name(self) -> str:
        return f"bayesian_p{self.prob_cutoff}"

    def check(self, scores: List[float], threshold: float) -> EarlyStopDecision:
        n = len(scores)

        if n < self.min_trials:
            return EarlyStopDecision(
                should_stop=False,
                prediction="uncertain",
                confidence=0.5,
                trials_used=n,
                reason=f"need at least {self.min_trials} trials",
            )

        mean, posterior_se = _sample_mean_and_se(scores)
        if not (math.isfinite(mean) and math.isfinite(posterior_se)):
            return EarlyStopDecision(
                should_stop=False,
                prediction="uncertain",
                confidence=0.5,
                trials_used=n,
                reason="non-finite scores observed",
            )

        if not math.isfinite(threshold):
            return EarlyStopDecision(
                should_stop=False,
                prediction="uncertain",
                confidence=0.5,
                trials_used=n,
                reason="non-finite threshold",
            )

        # Avoid division by zero
        if posterior_se < 1e-10:
            # All scores are identical
            if mean > threshold:
                return EarlyStopDecision(
                    should_stop=True,
                    prediction="beats",
                    confidence=1.0,
                    trials_used=n,
                    reason="all scores identical and above threshold",
                )
            else:
                return EarlyStopDecision(
                    should_stop=True,
                    prediction="fails",
                    confidence=1.0,
                    trials_used=n,
                    reason="all scores identical and below threshold",
                )

        # P(μ > threshold | data) using normal approximation
        prob_beats = _normal_sf((threshold - mean) / posterior_se)

        if prob_beats < self.prob_cutoff:
            return EarlyStopDecision(
                should_stop=True,
                prediction="fails",
                confidence=1 - prob_beats,
                trials_used=n,
                reason=f"P(beats)={prob_beats:.4f} < {self.prob_cutoff}",
            )
        elif prob_beats > (1 - self.prob_cutoff):
            return EarlyStopDecision(
                should_stop=True,
                prediction="beats",
                confidence=prob_beats,
                trials_used=n,
                reason=f"P(beats)={prob_beats:.4f} > {1 - self.prob_cutoff}",
            )

        return EarlyStopDecision(
            should_stop=False,
            prediction="uncertain",
            confidence=prob_beats,
            trials_used=n,
            reason=f"P(beats)={prob_beats:.4f}, continuing",
        )


class ConfidenceIntervalEarlyStop(EarlyStopMethod):
    """
    Early stopping based on confidence intervals.

    Stops when the CI for the mean is entirely above or below threshold.
    """

    def __init__(self, confidence: float = 0.90, min_trials: int = 3):
        """
        Args:
            confidence: Confidence level for the interval (e.g., 0.90 for 90% CI).
            min_trials: Minimum trials before considering early stop.
        """
        self.confidence = confidence
        self.min_trials = min_trials

    @property
    def name(self) -> str:
        return f"ci_{int(self.confidence * 100)}"

    def check(self, scores: List[float], threshold: float) -> EarlyStopDecision:
        n = len(scores)

        if n < self.min_trials or n < 2:
            return EarlyStopDecision(
                should_stop=False,
                prediction="uncertain",
                confidence=0.5,
                trials_used=n,
                reason=f"need at least {max(self.min_trials, 2)} trials",
            )

        mean, se = _sample_mean_and_se(scores)
        if not (math.isfinite(mean) and math.isfinite(se)):
            return EarlyStopDecision(
                should_stop=False,
                prediction="uncertain",
                confidence=0.5,
                trials_used=n,
                reason="non-finite scores observed",
            )

        if not math.isfinite(threshold):
            return EarlyStopDecision(
                should_stop=False,
                prediction="uncertain",
                confidence=0.5,
                trials_used=n,
                reason="non-finite threshold",
            )

        # Handle zero standard error
        if se < 1e-10:
            if mean > threshold:
                return EarlyStopDecision(
                    should_stop=True,
                    prediction="beats",
                    confidence=1.0,
                    trials_used=n,
                    reason="all scores identical and above threshold",
                )
            else:
                return EarlyStopDecision(
                    should_stop=True,
                    prediction="fails",
                    confidence=1.0,
                    trials_used=n,
                    reason="all scores identical and below threshold",
                )

        # Two-sided confidence interval
        t_crit = _t_critical(self.confidence, n - 1)
        lower = mean - t_crit * se
        upper = mean + t_crit * se

        if upper < threshold:
            return EarlyStopDecision(
                should_stop=True,
                prediction="fails",
                confidence=self.confidence,
                trials_used=n,
                reason=f"CI upper bound {upper:.4f} < threshold {threshold}",
            )
        elif lower > threshold:
            return EarlyStopDecision(
                should_stop=True,
                prediction="beats",
                confidence=self.confidence,
                trials_used=n,
                reason=f"CI lower bound {lower:.4f} > threshold {threshold}",
            )

        return EarlyStopDecision(
            should_stop=False,
            prediction="uncertain",
            confidence=self.confidence,
            trials_used=n,
            reason=f"CI [{lower:.4f}, {upper:.4f}] contains threshold {threshold}",
        )


class HybridEarlyStop(EarlyStopMethod):
    """
    Hybrid early stopping combining Bayesian probability and CI bounds.

    Stops if either:
    - The CI upper bound is below threshold (certain fail)
    - The Bayesian P(beats) is below prob_cutoff (likely fail)
    - The Bayesian P(beats) is above 1-prob_cutoff (likely beats)
    """

    def __init__(
        self,
        prob_cutoff: float = 0.05,
        ci_confidence: float = 0.90,
        min_trials: int = 3,
    ):
        """
        Args:
            prob_cutoff: Bayesian probability cutoff for stopping.
            ci_confidence: Confidence level for CI check.
            min_trials: Minimum trials before considering early stop.
        """
        self.prob_cutoff = prob_cutoff
        self.ci_confidence = ci_confidence
        self.min_trials = min_trials

    @property
    def name(self) -> str:
        return "hybrid"

    def check(self, scores: List[float], threshold: float) -> EarlyStopDecision:
        n = len(scores)

        if n < self.min_trials or n < 2:
            return EarlyStopDecision(
                should_stop=False,
                prediction="uncertain",
                confidence=0.5,
                trials_used=n,
                reason=f"need at least {max(self.min_trials, 2)} trials",
            )

        mean, se = _sample_mean_and_se(scores)
        if not (math.isfinite(mean) and math.isfinite(se)):
            return EarlyStopDecision(
                should_stop=False,
                prediction="uncertain",
                confidence=0.5,
                trials_used=n,
                reason="non-finite scores observed",
            )

        if not math.isfinite(threshold):
            return EarlyStopDecision(
                should_stop=False,
                prediction="uncertain",
                confidence=0.5,
                trials_used=n,
                reason="non-finite threshold",
            )

        # Handle zero standard error
        if se < 1e-10:
            if mean > threshold:
                return EarlyStopDecision(
                    should_stop=True,
                    prediction="beats",
                    confidence=1.0,
                    trials_used=n,
                    reason="all scores identical and above threshold",
                )
            else:
                return EarlyStopDecision(
                    should_stop=True,
                    prediction="fails",
                    confidence=1.0,
                    trials_used=n,
                    reason="all scores identical and below threshold",
                )

        # Bayesian probability
        prob_beats = _normal_sf((threshold - mean) / se)

        # CI upper bound
        t_crit = _t_critical(self.ci_confidence, n - 1)
        upper_bound = mean + t_crit * se

        # Check CI first (stronger signal)
        if upper_bound < threshold:
            return EarlyStopDecision(
                should_stop=True,
                prediction="fails",
                confidence=self.ci_confidence,
                trials_used=n,
                reason=f"CI upper {upper_bound:.4f} < threshold (P(beats)={prob_beats:.4f})",
            )

        # Then check Bayesian probability
        if prob_beats < self.prob_cutoff:
            return EarlyStopDecision(
                should_stop=True,
                prediction="fails",
                confidence=1 - prob_beats,
                trials_used=n,
                reason=f"P(beats)={prob_beats:.4f} < {self.prob_cutoff}",
            )
        elif prob_beats > (1 - self.prob_cutoff):
            return EarlyStopDecision(
                should_stop=True,
                prediction="beats",
                confidence=prob_beats,
                trials_used=n,
                reason=f"P(beats)={prob_beats:.4f} > {1 - self.prob_cutoff}",
            )

        return EarlyStopDecision(
            should_stop=False,
            prediction="uncertain",
            confidence=prob_beats,
            trials_used=n,
            reason=f"P(beats)={prob_beats:.4f}, upper={upper_bound:.4f}, continuing",
        )


def create_early_stop_method(
    method: str = "none",
    prob_cutoff: float = 0.05,
    ci_confidence: float = 0.90,
    min_trials: int = 3,
) -> EarlyStopMethod:
    """
    Factory function to create an early stopping method.

    Args:
        method: One of "none", "bayesian", "ci", "hybrid".
        prob_cutoff: Probability cutoff for Bayesian/Hybrid methods.
        ci_confidence: Confidence level for CI/Hybrid methods.
        min_trials: Minimum trials before considering early stop.

    Returns:
        An EarlyStopMethod instance.
    """
    method = method.lower()

    if method == "none" or method == "no_early_stop":
        return NoEarlyStop()
    elif method == "bayesian":
        return BayesianEarlyStop(prob_cutoff=prob_cutoff, min_trials=min_trials)
    elif method == "ci" or method == "confidence_interval":
        return ConfidenceIntervalEarlyStop(
            confidence=ci_confidence, min_trials=min_trials
        )
    elif method == "hybrid":
        return HybridEarlyStop(
            prob_cutoff=prob_cutoff,
            ci_confidence=ci_confidence,
            min_trials=min_trials,
        )
    else:
        raise ValueError(
            f"Unknown early stop method: {method}. "
            f"Choose from: none, bayesian, ci, hybrid"
        )
