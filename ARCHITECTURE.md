# Architecture

`bandit_strategies` is a small, zero-dependency library. There is no I/O and no
state beyond the optional `random.Random` you inject; every strategy is a pure
function of the arm-statistics mapping you pass in.

## Module map

| Module | Responsibility |
|--------|----------------|
| `bandit_strategies/base.py` | `BanditStrategy` ABC (`allocate` + `evaluate`) and the typed errors `StrategyError` / `InsufficientSamples`. No domain, no I/O. |
| `bandit_strategies/thompson_sampling.py` | `ThompsonSamplingStrategy` — Beta-Bernoulli conjugate posterior; `allocate` samples `Beta(α+s, β+f)` per arm, `evaluate` returns the posterior mean. |
| `bandit_strategies/epsilon_greedy.py` | `EpsilonGreedyStrategy` — explore with probability ε, else exploit the best observed mean. |
| `bandit_strategies/ucb1.py` | `UCB1Strategy` — `mean + sqrt(2·ln(N)/n)` upper bound; infinite bound for unsampled arms; deterministic cold-start tie-break. |
| `bandit_strategies/random_baseline.py` | `RandomBaselineStrategy` — uniform random control. |
| `bandit_strategies/registry.py` | `resolve_strategy(id, **kwargs)` and `available_strategies()` — id → strategy instance. |
| `bandit_strategies/__init__.py` | Re-exports the public API and `__version__`. |

## Data flow

```
arms_state {arm_id: {"successes": s, "failures": f}}
        │
        ├─ resolve_strategy("ucb1")            ──► BanditStrategy instance
        │
        ├─ strategy.evaluate(arms_state)       ──► {arm_id: score}   (ranking / verdicts)
        │
        └─ strategy.allocate(arms_state)       ──► arm_id            (next pull)
```

## Seams (injection points)

| Seam | How to use it |
|------|----------------|
| **Which strategy** | `resolve_strategy("thompson_sampling" | "epsilon_greedy" | "ucb1" | "random_baseline")` — by id, so config can drive it. |
| **Randomness** | Pass `rng=random.Random(seed)` to any strategy (forwarded through the registry). Deterministic in tests, replayable in prod. |
| **Thompson priors** | `ThompsonSamplingStrategy(prior_alpha=..., prior_beta=...)` — encode a prior belief per the Beta conjugate. |
| **Exploration rate** | `EpsilonGreedyStrategy(epsilon=...)` — the explore probability. |
| **Arm-stat schema** | Strategies read `state.get("successes", 0)` / `state.get("failures", 0)`; add extra keys freely (they're ignored), or adapt your store to those two. |
| **New strategy** | Subclass `BanditStrategy`, set `strategy_id`, implement `allocate` + `evaluate`, and add it to `registry._STRATEGIES`. |
| Runtime dependencies | **None.** |

## Design invariants

- **Math is verbatim.** The Beta-Bernoulli posterior, the UCB1 confidence term, and the explore/exploit split are implemented exactly as in the literature and are not "tuned" away from it.
- **Forced exploration.** UCB1 gives any unsampled arm (`n == 0`) an infinite bound so it is tried before any sampled arm.
- **Deterministic cold start.** With zero total pulls, UCB1 picks the lexicographically-first arm so behavior is reproducible across runs.
- **Reproducible by construction.** All randomness flows through an injectable `random.Random`; given the same seed and inputs, `allocate` is deterministic.
- **Domain-neutral.** No business vocabulary; arms are opaque ids and outcomes are successes/failures.
