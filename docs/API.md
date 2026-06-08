# API reference

```python
from bandit_strategies import (
    BanditStrategy, StrategyError, InsufficientSamples,
    ThompsonSamplingStrategy, EpsilonGreedyStrategy, UCB1Strategy, RandomBaselineStrategy,
    resolve_strategy, available_strategies, UnknownStrategy,
)
```

All strategies operate on an **arm-statistics mapping**:

```python
arms_state: dict[str, dict]  # {arm_id: {"successes": int, "failures": int, ...}}
```

Only `successes` and `failures` are read (default `0` if absent); other keys are ignored.

## `BanditStrategy` (ABC)

The shared interface. Subclasses set `strategy_id: str` and implement:

| Method | Returns | Meaning |
|--------|---------|---------|
| `allocate(arms_state) -> str` | an `arm_id` | the arm chosen for the next pull |
| `evaluate(arms_state) -> dict[str, float]` | `{arm_id: score}` | a per-arm score for ranking / verdicts |

`allocate` raises `StrategyError` if `arms_state` is empty.

## `ThompsonSamplingStrategy(prior_alpha=1.0, prior_beta=1.0, rng=None)`

Beta-Bernoulli conjugate posterior sampling.

- `allocate`: for each arm draws `theta = rng.betavariate(prior_alpha + s, prior_beta + f)` and returns the argmax.
- `evaluate`: returns the **posterior mean** `alpha / (alpha + beta)` where `alpha = prior_alpha + s`, `beta = prior_beta + f`.
- Raises `StrategyError` if either prior is `<= 0`.

## `EpsilonGreedyStrategy(epsilon=0.10, rng=None)`

- `allocate`: with probability `epsilon`, returns `rng.choice(arms)` (explore); otherwise returns the arm with the highest observed mean (exploit).
- `evaluate`: observed mean `successes / (successes + failures)`, or `0.0` when an arm has no pulls.
- Raises `StrategyError` if `epsilon` is outside `[0, 1]`.

## `UCB1Strategy()`

Auer et al. (2002) upper confidence bound. Deterministic (no RNG).

- `allocate`:
  - if total pulls across all arms is `0`, returns the lexicographically-first arm (cold-start tie-break);
  - an arm with `0` pulls gets bound `float("inf")` (forced exploration);
  - otherwise its bound is `mean + sqrt(2 * ln(total_n) / n)`;
  - returns the arm with the highest bound.
- `evaluate`: observed mean (same as epsilon-greedy).

## `RandomBaselineStrategy(rng=None)`

- `allocate`: `rng.choice(arms)` (uniform random).
- `evaluate`: `0.0` for every arm (it has no opinion — it's a control).

## `resolve_strategy(strategy_id, **kwargs) -> BanditStrategy`

Construct a registered strategy by id, forwarding `**kwargs` to its constructor
(e.g. `epsilon=`, `prior_alpha=`, `rng=`). Raises `UnknownStrategy` (a
`KeyError` subclass) if `strategy_id` is not registered.

Registered ids: `"thompson_sampling"`, `"epsilon_greedy"`, `"ucb1"`, `"random_baseline"`.

## `available_strategies() -> tuple[str, ...]`

The registered strategy ids, sorted.

## Errors

| Error | Raised when |
|-------|-------------|
| `StrategyError` | empty arm set, non-positive Thompson prior, out-of-range epsilon |
| `InsufficientSamples` *(subclass of `StrategyError`)* | reserved for strategies that cannot score without data |
| `UnknownStrategy` *(subclass of `KeyError`)* | `resolve_strategy` given an unregistered id |
