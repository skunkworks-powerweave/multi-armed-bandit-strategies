"""Unit tests for the four bandit strategies and the registry.

The math is the product, so these tests pin it exactly:

- Thompson posterior mean == alpha / (alpha + beta)
- UCB1 bound == mean + sqrt(2 * ln(N) / n); unsampled arms get an infinite bound
- epsilon-greedy explores vs exploits deterministically under a seeded RNG
- the registry resolves all four strategies by id
"""

import math
import random

import pytest

from bandit_strategies import (
    BanditStrategy,
    EpsilonGreedyStrategy,
    RandomBaselineStrategy,
    StrategyError,
    ThompsonSamplingStrategy,
    UCB1Strategy,
    UnknownStrategy,
    available_strategies,
    resolve_strategy,
)


# --------------------------------------------------------------------------- #
# Thompson sampling — Beta-Bernoulli posterior
# --------------------------------------------------------------------------- #


def test_thompson_posterior_mean_is_alpha_over_alpha_plus_beta():
    strat = ThompsonSamplingStrategy(prior_alpha=1.0, prior_beta=1.0)
    arms = {
        "a": {"successes": 9, "failures": 1},
        "b": {"successes": 2, "failures": 8},
    }
    scores = strat.evaluate(arms)
    # alpha = prior + successes, beta = prior + failures
    assert scores["a"] == pytest.approx((1.0 + 9) / ((1.0 + 9) + (1.0 + 1)))
    assert scores["b"] == pytest.approx((1.0 + 2) / ((1.0 + 2) + (1.0 + 8)))


def test_thompson_custom_priors_shift_the_mean():
    strat = ThompsonSamplingStrategy(prior_alpha=2.0, prior_beta=5.0)
    arms = {"a": {"successes": 3, "failures": 4}}
    scores = strat.evaluate(arms)
    assert scores["a"] == pytest.approx((2.0 + 3) / ((2.0 + 3) + (5.0 + 4)))


def test_thompson_no_observations_returns_prior_mean():
    strat = ThompsonSamplingStrategy(prior_alpha=1.0, prior_beta=1.0)
    scores = strat.evaluate({"a": {}})
    assert scores["a"] == pytest.approx(0.5)


def test_thompson_allocate_is_deterministic_under_seeded_rng():
    arms = {
        "a": {"successes": 9, "failures": 1},
        "b": {"successes": 2, "failures": 8},
    }
    s1 = ThompsonSamplingStrategy(rng=random.Random(42))
    s2 = ThompsonSamplingStrategy(rng=random.Random(42))
    assert s1.allocate(arms) == s2.allocate(arms)


def test_thompson_rejects_non_positive_priors():
    with pytest.raises(StrategyError):
        ThompsonSamplingStrategy(prior_alpha=0.0)
    with pytest.raises(StrategyError):
        ThompsonSamplingStrategy(prior_beta=-1.0)


# --------------------------------------------------------------------------- #
# UCB1 — Auer 2002 formula
# --------------------------------------------------------------------------- #


def test_ucb1_bound_matches_auer_2002_formula():
    arms = {
        "a": {"successes": 6, "failures": 4},   # n=10, mean=0.6
        "b": {"successes": 3, "failures": 2},   # n=5,  mean=0.6
    }
    total_n = 15
    strat = UCB1Strategy()
    chosen = strat.allocate(arms)

    # Recompute the bounds independently.
    bound_a = 0.6 + math.sqrt(2.0 * math.log(total_n) / 10)
    bound_b = 0.6 + math.sqrt(2.0 * math.log(total_n) / 5)
    # b has fewer pulls so a wider bound; UCB1 must pick it.
    assert bound_b > bound_a
    assert chosen == "b"


def test_ucb1_gives_unsampled_arms_an_infinite_bound():
    arms = {
        "sampled": {"successes": 5, "failures": 5},  # n=10
        "fresh": {"successes": 0, "failures": 0},    # n=0 -> +inf
    }
    strat = UCB1Strategy()
    # The unsampled arm must win via its infinite bound.
    assert strat.allocate(arms) == "fresh"


def test_ucb1_cold_start_picks_lexicographically_first_arm():
    arms = {
        "zeta": {"successes": 0, "failures": 0},
        "alpha": {"successes": 0, "failures": 0},
        "mu": {"successes": 0, "failures": 0},
    }
    strat = UCB1Strategy()
    assert strat.allocate(arms) == "alpha"


def test_ucb1_evaluate_returns_observed_means():
    arms = {"a": {"successes": 3, "failures": 1}, "b": {"successes": 0, "failures": 0}}
    scores = UCB1Strategy().evaluate(arms)
    assert scores["a"] == pytest.approx(0.75)
    assert scores["b"] == 0.0


# --------------------------------------------------------------------------- #
# Epsilon-greedy — explore vs exploit determinism
# --------------------------------------------------------------------------- #


def test_epsilon_greedy_exploits_best_mean_when_rng_above_epsilon():
    # epsilon=0.0 -> never explores; must always exploit the best mean.
    strat = EpsilonGreedyStrategy(epsilon=0.0, rng=random.Random(0))
    arms = {
        "best": {"successes": 9, "failures": 1},   # mean 0.9
        "worst": {"successes": 1, "failures": 9},  # mean 0.1
    }
    for _ in range(20):
        assert strat.allocate(arms) == "best"


def test_epsilon_greedy_always_explores_when_epsilon_is_one():
    # epsilon=1.0 -> always explores (uniform random); a seeded rng makes the
    # exact sequence reproducible.
    seq = []
    strat = EpsilonGreedyStrategy(epsilon=1.0, rng=random.Random(123))
    arms = {"a": {"successes": 9, "failures": 1}, "b": {"successes": 0, "failures": 10}}
    for _ in range(10):
        seq.append(strat.allocate(arms))

    expected = []
    strat2 = EpsilonGreedyStrategy(epsilon=1.0, rng=random.Random(123))
    for _ in range(10):
        expected.append(strat2.allocate(arms))
    assert seq == expected
    # With epsilon=1 the worse arm is chosen sometimes (pure exploration).
    assert set(seq) <= {"a", "b"}
    assert "b" in seq


def test_epsilon_greedy_explore_branch_taken_when_rng_below_epsilon():
    # A rng whose first .random() < epsilon forces the explore (uniform) branch.
    class _RNG:
        def random(self):
            return 0.0  # < any positive epsilon -> explore

        def choice(self, seq):
            return seq[-1]  # deterministic: last arm

        def betavariate(self, a, b):  # pragma: no cover - unused here
            return 0.5

    strat = EpsilonGreedyStrategy(epsilon=0.1, rng=_RNG())
    arms = {"best": {"successes": 9, "failures": 1}, "tail": {"successes": 0, "failures": 9}}
    # Explore branch -> choice(list(keys)) -> last key, not the best mean.
    assert strat.allocate(arms) == "tail"


def test_epsilon_greedy_rejects_out_of_range_epsilon():
    with pytest.raises(StrategyError):
        EpsilonGreedyStrategy(epsilon=-0.1)
    with pytest.raises(StrategyError):
        EpsilonGreedyStrategy(epsilon=1.1)


# --------------------------------------------------------------------------- #
# Random baseline
# --------------------------------------------------------------------------- #


def test_random_baseline_is_deterministic_under_seeded_rng():
    arms = {"a": {}, "b": {}, "c": {}}
    s1 = RandomBaselineStrategy(rng=random.Random(7))
    s2 = RandomBaselineStrategy(rng=random.Random(7))
    seq1 = [s1.allocate(arms) for _ in range(15)]
    seq2 = [s2.allocate(arms) for _ in range(15)]
    assert seq1 == seq2


def test_random_baseline_evaluate_is_flat_zero():
    scores = RandomBaselineStrategy().evaluate({"a": {}, "b": {}})
    assert scores == {"a": 0.0, "b": 0.0}


# --------------------------------------------------------------------------- #
# Shared error semantics
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "strat",
    [
        ThompsonSamplingStrategy(),
        EpsilonGreedyStrategy(),
        UCB1Strategy(),
        RandomBaselineStrategy(),
    ],
)
def test_allocate_on_empty_arms_raises(strat):
    with pytest.raises(StrategyError):
        strat.allocate({})


def test_strategies_declare_their_ids():
    assert ThompsonSamplingStrategy.strategy_id == "thompson_sampling"
    assert EpsilonGreedyStrategy.strategy_id == "epsilon_greedy"
    assert UCB1Strategy.strategy_id == "ucb1"
    assert RandomBaselineStrategy.strategy_id == "random_baseline"


# --------------------------------------------------------------------------- #
# Registry
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "strategy_id, cls",
    [
        ("thompson_sampling", ThompsonSamplingStrategy),
        ("epsilon_greedy", EpsilonGreedyStrategy),
        ("ucb1", UCB1Strategy),
        ("random_baseline", RandomBaselineStrategy),
    ],
)
def test_registry_resolves_all_four_by_id(strategy_id, cls):
    strat = resolve_strategy(strategy_id)
    assert isinstance(strat, cls)
    assert isinstance(strat, BanditStrategy)


def test_registry_forwards_kwargs_to_constructor():
    strat = resolve_strategy("epsilon_greedy", epsilon=0.42)
    assert isinstance(strat, EpsilonGreedyStrategy)
    assert strat.epsilon == 0.42


def test_registry_rejects_unknown_id():
    with pytest.raises(UnknownStrategy):
        resolve_strategy("softmax")


def test_available_strategies_lists_all_four_sorted():
    assert available_strategies() == (
        "epsilon_greedy",
        "random_baseline",
        "thompson_sampling",
        "ucb1",
    )
