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


def _make(cls, *, auto_decay=None, asymmetric_scaling=False, **kwargs):
    return cls(
        n_arms=3,
        seed=0,
        auto_decay=auto_decay,
        shift_by_baseline=asymmetric_scaling,
        shift_by_parent=False,
        asymmetric_scaling=asymmetric_scaling,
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
def test_auto_decay_tracks_the_only_seen_arm(cls, low, high):
    bandit = _make(cls, auto_decay=0.95)
    bandit.update(0, reward=low)
    bandit.update(0, reward=high)

    # The first reward has already decayed once when the second arrives.
    mean = (0.95 * low + high) / 1.95
    assert bandit._obs_min == pytest.approx(0.95 * low + 0.05 * mean)
    assert bandit._obs_max == pytest.approx(0.95 * high + 0.05 * mean)
    for _ in range(5):
        previous_min, previous_max = bandit._obs_min, bandit._obs_max
        bandit.decay(0.95)
        assert previous_min < bandit._obs_min < mean < bandit._obs_max < previous_max


@pytest.mark.parametrize("cls", [AsymmetricUCB, ThompsonSampler])
@pytest.mark.parametrize("low, high", [(100.0, 105.0), (-105.0, -100.0)])
def test_auto_decay_preserves_full_scale_between_seen_arms(cls, low, high):
    bandit = _make(cls, auto_decay=0.95)
    bandit.update(0, reward=low)
    bandit.update(1, reward=high)

    assert (bandit._obs_min, bandit._obs_max) == pytest.approx((low, high))
    if cls is AsymmetricUCB:
        scaled = bandit._normalized_means([0, 1])
    else:
        scaled = [bandit.reshift_in_range(r, is_real=True) for r in (low, high)]
    np.testing.assert_allclose(scaled, [0.0, 1.0], atol=1e-12)


def _with_history(cls, asymmetric_scaling=False):
    """Two means (4, 8) inside the historical range (2, 10), one unseen arm."""
    bandit = _make(cls, asymmetric_scaling=asymmetric_scaling, exponential_base=None)
    for arm, reward in [(0, 2.0), (0, 6.0), (1, 10.0), (1, 6.0)]:
        bandit.update(arm, reward=reward)
    return bandit


@pytest.mark.parametrize("cls", [AsymmetricUCB, ThompsonSampler])
def test_symmetric_range_converges_to_seen_means(cls):
    bandit = _with_history(cls)
    for _ in range(20):
        previous_min, previous_max = bandit._obs_min, bandit._obs_max
        bandit.decay(0.5)
        assert previous_min < bandit._obs_min <= 4.0
        assert 8.0 <= bandit._obs_max < previous_max
    assert (bandit._obs_min, bandit._obs_max) == pytest.approx((4.0, 8.0))


@pytest.mark.parametrize("cls", [AsymmetricUCB, ThompsonSampler])
@pytest.mark.parametrize("all_seen", [False, True])
def test_asymmetric_decay_keeps_zero_anchor(cls, all_seen):
    bandit = _with_history(cls, asymmetric_scaling=True)
    if all_seen:
        # An unseen arm's zero would mask drift of the lower bound.
        bandit.update(2, reward=3.0)

    for _ in range(10):
        previous_max = bandit._obs_max
        bandit.decay(0.5)
        assert bandit._obs_min == 0.0
        assert bandit._obs_max == pytest.approx((previous_max + 8.0) / 2)
        assert 8.0 <= bandit._obs_max < previous_max


@pytest.mark.parametrize("cls", [AsymmetricUCB, ThompsonSampler])
def test_asymmetric_auto_decay_keeps_zero_anchor(cls):
    bandit = _make(cls, asymmetric_scaling=True, exponential_base=None, auto_decay=0.95)
    for arm, reward in [(0, 10.0), (0, 6.0), (1, 4.0), (2, 3.0), (0, 5.0)]:
        peak = max(bandit._obs_max, reward)
        bandit.update(arm, reward=reward)
        highest_mean = max(bandit._mean()[bandit.divs > 0])
        assert bandit._obs_min == 0.0
        assert bandit._obs_max == pytest.approx(0.95 * peak + 0.05 * highest_mean)
        assert bandit._obs_max >= highest_mean


@pytest.mark.parametrize("cls", [AsymmetricUCB, ThompsonSampler])
def test_decay_preserves_constant_rewards(cls):
    bandit = _make(cls)
    bandit.update(0, reward=7.0)
    bandit.update(0, reward=7.0)
    assert not bandit._have_obs_range()
    bandit.decay(0.5)
    assert bandit._obs_min == bandit._obs_max == 7.0


@pytest.mark.parametrize("cls", [AsymmetricUCB, ThompsonSampler])
def test_decay_without_seen_arms_preserves_range(cls):
    bandit = _make(cls)
    bandit._obs_min, bandit._obs_max = 2.0, 10.0
    bandit.decay(0.5)
    assert (bandit._obs_min, bandit._obs_max) == (2.0, 10.0)


@pytest.mark.parametrize("cls", [AsymmetricUCB, ThompsonSampler])
def test_decay_ignores_nonfinite_seen_means(cls):
    bandit = _with_history(cls)
    bandit.s[0] = np.nan
    bandit.decay(0.5)  # Only the mean of 8 is usable.
    assert (bandit._obs_min, bandit._obs_max) == (5.0, 9.0)
    bandit.s[1] = np.inf
    bandit.decay(0.5)
    assert (bandit._obs_min, bandit._obs_max) == (5.0, 9.0)


@pytest.mark.parametrize("cls", [AsymmetricUCB, ThompsonSampler])
def test_decay_with_adaptive_scale_disabled_preserves_range(cls):
    bandit = _make(cls, adaptive_scale=False)
    bandit.update(0, reward=6.0)
    bandit._obs_min, bandit._obs_max = 2.0, 10.0
    bandit.decay(0.5)
    assert (bandit._obs_min, bandit._obs_max) == (2.0, 10.0)


@pytest.mark.parametrize("cls", [AsymmetricUCB, ThompsonSampler])
def test_decay_factor_one_preserves_range(cls):
    bandit = _with_history(cls)
    bandit.decay(1.0)
    assert (bandit._obs_min, bandit._obs_max) == (2.0, 10.0)


@pytest.mark.parametrize("cls", [AsymmetricUCB, ThompsonSampler])
@pytest.mark.parametrize("factor", [0.0, -0.5, 1.1, float("nan")])
def test_decay_rejects_invalid_factors(cls, factor):
    bandit = _with_history(cls)
    with pytest.raises(ValueError, match="factor"):
        bandit.decay(factor)


@pytest.mark.parametrize("cls", [AsymmetricUCB, ThompsonSampler])
@pytest.mark.parametrize("asymmetric", [False, True])
@pytest.mark.parametrize("decay_before_save", [False, True])
def test_linear_decay_state_round_trip(cls, asymmetric, decay_before_save, tmp_path):
    source = _with_history(cls, asymmetric)
    if decay_before_save:
        source.decay(0.5)

    memory = _make(cls, asymmetric_scaling=asymmetric, exponential_base=None)
    memory.set_state(source.get_state())
    path = tmp_path / "bandit.json"
    source.save_state(path)
    disk = _make(cls, asymmetric_scaling=asymmetric, exponential_base=None)
    disk.load_state(path)

    for restored in (memory, disk):
        assert restored._obs_min == source._obs_min
        assert restored._obs_max == source._obs_max
        np.testing.assert_array_equal(restored.s, source.s)
        np.testing.assert_array_equal(restored.divs, source.divs)
        restored.decay(0.5)
        expected_min = 3.5 if decay_before_save else 3.0
        assert restored._obs_min == (0.0 if asymmetric else expected_min)
        assert restored._obs_max == (8.5 if decay_before_save else 9.0)


@pytest.mark.parametrize("cls", [AsymmetricUCB, ThompsonSampler])
@pytest.mark.parametrize("asymmetric", [False, True])
def test_decay_after_arm_layout_change(cls, asymmetric):
    source = _make(
        cls,
        arm_names=["a", "b", "removed"],
        asymmetric_scaling=asymmetric,
        exponential_base=None,
    )
    source.update("a", reward=4.0)
    source.update("b", reward=8.0)
    source.update("removed", reward=100.0)
    restored = _make(
        cls,
        arm_names=["b", "new", "a"],
        asymmetric_scaling=asymmetric,
        exponential_base=None,
    )
    restored.set_state(source.get_state())
    restored.decay(0.5)
    np.testing.assert_allclose(restored._mean(), [8.0, 0.0, 4.0])
    assert restored._obs_min == (0.0 if asymmetric else 4.0)
    assert restored._obs_max == 8.0


@pytest.mark.parametrize("cls", [AsymmetricUCB, ThompsonSampler])
def test_exponential_decay_with_unseen_arms(cls):
    bandit = _make(cls, asymmetric_scaling=True, exponential_base=1.0)
    # In exp space the contributions are 4 and 1, with a peak of 4.
    bandit.update(0, reward=np.log(5.0))
    bandit.update(0, reward=np.log(2.0))
    bandit.decay(0.75)

    # Exponential decay maps x to 0.75 * x / (1 + 0.25 * x).
    assert np.exp(bandit.s[0]) == pytest.approx(5.0 / 3.0)
    assert np.exp(bandit._obs_max) == pytest.approx(1.5)
    assert np.isneginf(bandit._obs_min)
    assert np.isneginf(bandit._mean()[1:]).all()
