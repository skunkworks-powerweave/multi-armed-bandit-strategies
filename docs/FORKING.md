# Forking this into your product

No domain code to strip — you supply the arm statistics and pick a strategy.

## 1. Track per-arm outcomes

Keep a mapping from your arm ids to Bernoulli counts. The strategies read only
two keys (`successes`, `failures`); any extra keys are ignored, so you can store
more next to them.

```python
arms_state = {
    "variant_a": {"successes": 41, "failures": 9},
    "variant_b": {"successes": 12, "failures": 38},
    "variant_c": {"successes": 0, "failures": 0},   # not yet tried
}
```

If your reward is not 0/1, bucket it into success/failure (e.g. "converted"
vs "did not") before calling these strategies, or add a custom strategy
(see step 4).

## 2. Pick a strategy by id and allocate

```python
import random
from bandit_strategies import resolve_strategy

# Drive this from config so ops can change it without a deploy.
strat = resolve_strategy(
    config["bandit_strategy"],     # "thompson_sampling" | "epsilon_greedy" | "ucb1" | "random_baseline"
    rng=random.Random(config.get("seed")),   # omit for nondeterministic prod, set for replay/tests
)

next_arm = strat.allocate(arms_state)
serve(next_arm)
```

## 3. Use `evaluate` for ranking / verdicts

`allocate` answers "what next"; `evaluate` answers "how good is each arm right
now" — use it to render a leaderboard or to decide when a winner is clear.

```python
scores = strat.evaluate(arms_state)   # {arm_id: score}
ranking = sorted(scores, key=scores.__getitem__, reverse=True)
```

## 4. Add your own strategy (optional)

Subclass the ABC, set a stable `strategy_id`, implement both methods, and
register it:

```python
from bandit_strategies import BanditStrategy
from bandit_strategies import registry

class SoftmaxStrategy(BanditStrategy):
    strategy_id = "softmax"
    def allocate(self, arms_state): ...
    def evaluate(self, arms_state): ...

registry._STRATEGIES["softmax"] = SoftmaxStrategy
```

## What NOT to change

- **The math.** The Beta-Bernoulli posterior, the UCB1 confidence term, and the explore/exploit split are correct as written — don't "simplify" them.
- **The infinite bound for unsampled arms** in UCB1 — removing it breaks forced exploration.
- **The injectable RNG.** Don't reach for module-level / global randomness; pass an RNG so your decisions stay reproducible.
- **The `allocate` / `evaluate` signatures** — they're the seam your callers depend on.
