# multi-armed-bandit-strategies

**Four pluggable multi-armed bandit allocators behind one interface, domain-neutral.**

When you have several options ("arms") and want to learn which performs best *while* you keep using them, you reach for a bandit. `bandit_strategies` gives you the four canonical allocators, each over the same plain mapping of observed outcomes:

```python
arms = {
    "a": {"successes": 9, "failures": 1},
    "b": {"successes": 2, "failures": 8},
    "c": {"successes": 0, "failures": 0},  # never tried
}
```

| id | strategy | how it picks the next arm |
|----|----------|---------------------------|
| `thompson_sampling` | **Thompson sampling** (Beta-Bernoulli) | sample θ from the conjugate posterior `Beta(α+s, β+f)` per arm, pick the argmax |
| `epsilon_greedy` | **epsilon-greedy** | with probability ε pick uniformly at random, otherwise pick the best observed mean |
| `ucb1` | **UCB1** (Auer et al., 2002) | pick the argmax of `mean + sqrt(2·ln(N)/n)`; never-tried arms get an infinite bound |
| `random_baseline` | **uniform random** | a control floor to measure the others against |

## The moat

The valuable, hard-to-fake part is the **exact, reproducible math behind one stable seam**. Each strategy implements two methods — `allocate(arms_state)` (which arm next) and `evaluate(arms_state)` (per-arm score) — so you can swap allocators by id without changing a line of surrounding code. The Beta-Bernoulli posterior, the UCB1 confidence term, and the explore/exploit split are implemented verbatim from the literature; the infinite-bound forced-exploration rule and the deterministic cold-start tie-break are the subtle bits people get wrong on a first pass. Every strategy takes an **injectable `random.Random`**, so allocation is fully deterministic in tests and replayable in production — which is exactly what you need to trust an online decision loop. Re-deriving all of that, then wiring it behind a clean registry, is far more work than adopting it as a ~200-line, zero-dependency primitive. See [docs/MOAT.md](docs/MOAT.md).

## Install

```bash
pip install -e .
```

Zero runtime dependencies — pure standard library, Python 3.9+.

## Quickstart

```python
import random
from bandit_strategies import resolve_strategy

arms = {
    "a": {"successes": 9, "failures": 1},
    "b": {"successes": 2, "failures": 8},
    "c": {"successes": 0, "failures": 0},
}

# Resolve any strategy by id; pass a seeded RNG for reproducibility.
strat = resolve_strategy("thompson_sampling", rng=random.Random(42))
print(strat.evaluate(arms))   # {'a': 0.833..., 'b': 0.25, 'c': 0.5}  (posterior means)
print(strat.allocate(arms))   # the arm chosen for the next pull

# UCB1 forces exploration of the never-tried arm via its infinite bound.
print(resolve_strategy("ucb1").allocate(arms))   # 'c'
```

## What's here

- `ThompsonSamplingStrategy`, `EpsilonGreedyStrategy`, `UCB1Strategy`, `RandomBaselineStrategy` — the four allocators
- `BanditStrategy` — the ABC they share (`allocate` + `evaluate`)
- `resolve_strategy(id, **kwargs)` / `available_strategies()` — the id-based registry
- `StrategyError` / `InsufficientSamples` / `UnknownStrategy` — typed errors

Full reference: [docs/API.md](docs/API.md). How to wire it into your system: [docs/FORKING.md](docs/FORKING.md).

## License

MIT — see [LICENSE](LICENSE).
