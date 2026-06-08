"""Minimal, runnable example — no domain dependencies.

    python examples/minimal/quickstart.py

Demonstrates: resolve a strategy by id, score arms from observed
successes/failures, and allocate the next pull deterministically with a
seeded RNG.
"""
import random

from bandit_strategies import available_strategies, resolve_strategy

# Per-arm Bernoulli bookkeeping: how many successes / failures each arm has seen.
arms = {
    "a": {"successes": 9, "failures": 1},   # strong so far
    "b": {"successes": 2, "failures": 8},   # weak so far
    "c": {"successes": 0, "failures": 0},   # never tried
}

print("registered strategies:", available_strategies())

# 1) Thompson sampling — deterministic posterior means + a seeded draw.
thompson = resolve_strategy("thompson_sampling", rng=random.Random(42))
print("\nThompson posterior means:", thompson.evaluate(arms))
print("Thompson allocates:", thompson.allocate(arms))

# 2) UCB1 — the never-tried arm wins on its infinite confidence bound.
ucb1 = resolve_strategy("ucb1")
print("\nUCB1 observed means:", ucb1.evaluate(arms))
print("UCB1 allocates (forced exploration of 'c'):", ucb1.allocate(arms))

# 3) Epsilon-greedy — mostly exploits the best mean; a seeded RNG is reproducible.
eps = resolve_strategy("epsilon_greedy", epsilon=0.1, rng=random.Random(7))
picks = [eps.allocate(arms) for _ in range(10)]
print("\nEpsilon-greedy 10 picks (seeded, reproducible):", picks)

# 4) Random baseline — a uniform control floor.
base = resolve_strategy("random_baseline", rng=random.Random(7))
print("\nRandom baseline 5 picks:", [base.allocate(arms) for _ in range(5)])
