"""Exponential scaling is only defined together with asymmetric clamping.

With ``asymmetric_scaling=False`` the accumulator ``s`` is updated linearly, so
it has to be initialised and read linearly too, whatever ``exponential_base``
is (it defaults to 1.0). Previously ``s`` started at ``-inf`` in that mode and
never left it, which collapsed model selection to uniform.
"""

import numpy as np
import pytest

from shinka.llm.prioritization import AsymmetricUCB, ThompsonSampler

REWARDS = [(0, 1.0), (1, 5.0), (2, 0.2), (0, 1.2), (1, 4.8), (2, 0.3)]


def _make(cls, **kwargs):
    return cls(
        n_arms=3,
        seed=0,
        auto_decay=None,
        shift_by_baseline=False,
        shift_by_parent=False,
        asymmetric_scaling=False,
        **kwargs,
    )


def _feed(bandit):
    for arm, reward in REWARDS:
        bandit.update(arm, reward=reward)
    return bandit


@pytest.mark.parametrize("cls", [AsymmetricUCB, ThompsonSampler])
def test_linear_mode_is_independent_of_exponential_base(cls):
    with_default = _feed(_make(cls))  # exponential_base left at its default
    explicit_none = _feed(_make(cls, exponential_base=None))

    assert not with_default.use_exponential_scaling
    assert np.all(np.isfinite(with_default.s))
    np.testing.assert_allclose(with_default.s, explicit_none.s)
    np.testing.assert_allclose(with_default._mean(), explicit_none._mean())
    np.testing.assert_allclose(with_default.posterior(), explicit_none.posterior())


def test_ucb_linear_mode_prefers_the_better_arm():
    bandit = _feed(_make(AsymmetricUCB))
    post = bandit.posterior()
    assert post[1] > post[0]
    assert post[1] > post[2]


def test_thompson_linear_mode_credits_the_better_arm():
    bandit = _feed(_make(ThompsonSampler))
    assert bandit.alpha[1] > bandit.alpha[2]


@pytest.mark.parametrize("cls", [AsymmetricUCB, ThompsonSampler])
def test_linear_mode_survives_decay(cls):
    bandit = _feed(_make(cls))
    bandit.decay(0.95)

    assert np.all(np.isfinite(bandit.s))
    assert np.isfinite(bandit._obs_min)
    assert np.isfinite(bandit._obs_max)
    assert bandit._have_obs_range()


@pytest.mark.parametrize("cls", [AsymmetricUCB, ThompsonSampler])
@pytest.mark.parametrize("low, high", [(100.0, 105.0), (-105.0, -100.0)])
def test_linear_decay_ignores_unseen_arms_for_obs_range(cls, low, high):
    bandit = cls(
        n_arms=3,
        seed=0,
        auto_decay=0.95,
        shift_by_baseline=False,
        shift_by_parent=False,
        asymmetric_scaling=False,
        adaptive_scale=True,
    )
    bandit.update(0, reward=low)
    bandit.update(0, reward=high)

    # First reward decays once before the second arrives.
    mean = (0.95 * low + high) / 1.95
    assert bandit._obs_min == pytest.approx(0.95 * low + 0.05 * mean)
    assert bandit._obs_max == pytest.approx(0.95 * high + 0.05 * mean)

    two_arms = cls(
        n_arms=3,
        seed=0,
        auto_decay=0.95,
        shift_by_baseline=False,
        shift_by_parent=False,
        asymmetric_scaling=False,
        adaptive_scale=True,
    )
    two_arms.update(0, reward=low)
    two_arms.update(1, reward=high)
    assert (two_arms._obs_min, two_arms._obs_max) == pytest.approx((low, high))


@pytest.mark.parametrize("cls", [AsymmetricUCB, ThompsonSampler])
@pytest.mark.parametrize("all_seen", [False, True])
def test_asymmetric_linear_decay_keeps_obs_min_at_zero(cls, all_seen):
    bandit = cls(
        n_arms=3,
        seed=0,
        auto_decay=0.95,
        shift_by_baseline=True,
        shift_by_parent=False,
        asymmetric_scaling=True,
        exponential_base=None,
        adaptive_scale=True,
    )
    bandit.set_baseline_score(0.0)
    bandit.update(0, reward=10.0)
    bandit.update(0, reward=12.0)
    bandit.update(1, reward=8.0)
    if all_seen:
        bandit.update(2, reward=9.0)

    assert bandit._obs_min == 0.0
    prev_max = bandit._obs_max
    bandit.decay(0.5)
    assert bandit._obs_min == 0.0
    assert bandit._obs_max <= prev_max
    assert bandit._obs_max >= float(np.max(bandit._mean()[bandit.divs > 0.0]))


@pytest.mark.parametrize("cls", [AsymmetricUCB, ThompsonSampler])
def test_linear_decay_skips_when_no_finite_seen_means(cls):
    bandit = _make(cls)
    bandit._obs_min, bandit._obs_max = 2.0, 10.0
    bandit.decay(0.5)
    assert (bandit._obs_min, bandit._obs_max) == (2.0, 10.0)

    bandit.update(0, reward=4.0)
    bandit.s[0] = np.nan
    bandit._obs_min, bandit._obs_max = 2.0, 10.0
    bandit.decay(0.5)
    assert (bandit._obs_min, bandit._obs_max) == (2.0, 10.0)
