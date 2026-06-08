# The moat: correct, reproducible bandit math behind one stable seam

## The problem

Online allocation — "keep using the options I have while learning which is best" — sounds simple and is repeatedly gotten wrong. Teams reach for the words *Thompson sampling* or *UCB1*, then ship a version that quietly diverges from the math: a confidence term with the wrong constant, an exploration rule that never actually tries the unsampled arm, an epsilon-greedy that re-rolls randomness in a way you can't replay, a cold-start that picks a different arm every run. Each of these silently degrades the decision quality the bandit was supposed to provide, and none of them fail loudly.

## The structural advantage

`bandit_strategies` makes the four canonical allocators a **typed, reproducible primitive** with the literature math implemented verbatim:

- **One seam, four strategies.** Every allocator implements the same two methods — `allocate(arms_state)` (which arm next) and `evaluate(arms_state)` (per-arm score). You select one by id, so configuration drives behavior and swapping is a one-line change, not a rewrite.
- **The math is the product.** The Beta-Bernoulli conjugate posterior, the UCB1 `mean + sqrt(2·ln(N)/n)` confidence term, and the explore/exploit split are coded exactly as published — not approximated, not "tuned."
- **Forced exploration is correct.** UCB1 hands any never-sampled arm an infinite bound, so it is always tried before a sampled arm — the subtle rule that makes the regret bound hold.
- **Deterministic where it counts.** The cold-start tie-break is fixed (lexicographic), and all randomness flows through an injectable RNG, so the same seed and inputs reproduce the same decisions — in tests and in production replay.

## Why it is hard to retrofit

The failure modes above are *plausible-looking*: code that compiles, runs, and returns an arm — just the wrong one, a little too often. Catching that requires deriving the math, then pinning it with tests that assert the exact posterior mean and the exact confidence term (which this library ships). Bolting reproducibility on afterward is worse: if your allocator re-rolled global randomness, you cannot replay last week's decisions to explain them. Adopting a correct, seeded primitive from day one means every allocation is explainable and every regression in the math fails a test.

## Where it pays off most

Anywhere you allocate scarce attention across competing options and want to learn online: ranking and recommendation, content/variant selection, routing, A/B-style experimentation with a learning loop, and any "explore vs exploit" budget. It pairs naturally with a governed decision layer — the bandit proposes the next arm; your governance decides whether acting on it needs a human.
