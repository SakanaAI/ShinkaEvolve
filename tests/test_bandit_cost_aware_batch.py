"""Cost-aware posterior batching must simulate the full requested batch."""

import numpy as np
import pytest

from shinka.llm.prioritization import AsymmetricUCB


@pytest.mark.parametrize("cost_aware_coef", [0.1, 0.5, 1.0])
def test_cost_aware_posterior_batch_simulates_all_samples(cost_aware_coef):
    bandit = AsymmetricUCB(
        n_arms=2,
        seed=0,
        auto_decay=None,
        epsilon=0.0,
        cost_aware_coef=cost_aware_coef,
    )
    for arm in range(2):
        bandit.update_submitted(arm)
        bandit.update(arm, reward=0.0)
        bandit.update_cost(arm, cost=1.0)

    calls = []
    original = bandit._epsilon_greedy

    def counting_epsilon_greedy(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    bandit._epsilon_greedy = counting_epsilon_greedy

    probs = bandit.posterior(samples=10)

    assert len(calls) == 10
    assert np.isclose(probs.sum(), 1.0)
    assert np.all(probs > 0.0), probs
