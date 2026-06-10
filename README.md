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

<!-- POWERWEAVE-SEO:START -->

---

## About Powerweave Skunkworks

**Powerweave Skunkworks** is the **AI R&D division** of [Powerweave Software Services](https://powerweave.com) — a rapid-innovation lab that turns real-world product feedback into working, reusable, open-source building blocks. Working in parallel to the main engineering backlog, a lean, cross-functional team of product and technology specialists (UX, data, software engineering, and AI) fast-tracks high-priority ideas into validated modules ready for full-scale build-out.

**`multi-armed-bandit-strategies`** is one such building block — a **de-domained, MIT-licensed, dependency-light** component extracted from Powerweave's internal R&D and engineered to be forked into any SaaS or enterprise product.

- 🧪 **Powerweave Skunkworks on GitHub** — the organization hosting this repository
- 🌐 **Powerweave** — https://powerweave.com
- 💼 **Powerweave on LinkedIn** — https://www.linkedin.com/company/powerweave

## About Powerweave

[Powerweave Software Services Pvt. Ltd.](https://powerweave.com) is a digital-transformation company founded in 2001 and headquartered in Mumbai, India. With **25+ years of experience**, **1,700+ professionals**, and **350+ global customers**, Powerweave builds platforms, processes, and teams across **enterprise eCommerce, AI-powered procurement, Microsoft Dynamics ERP, business services, and sustainability** — with a strong focus on **cutting-edge AI automation** that streamlines workflows, reduces manual errors, and accelerates decision-making. Powerweave is **ISO 27001:2013** certified.

**Explore Powerweave**
- 🌐 Website — https://powerweave.com
- 💼 LinkedIn — https://www.linkedin.com/company/powerweave
- 𝕏 Twitter / X — https://twitter.com/powerweave
- ▶️ YouTube — https://www.youtube.com/channel/UCE1t_rg38z4n5BAg29PDZFA
- 📘 Facebook — https://www.facebook.com/PowerweaveSoftwareSolutions/
- 🛒 Enterprise eCommerce — https://www.powerweave.com/solutions/enterprise-ecommerce/
- 📦 AI-Powered Procurement — https://www.powerweave.com/solutions/procurement/
- 🧮 Microsoft Dynamics ERP — https://www.powerweave.com/solutions/microsoft-dynamics-erp/
- 🌱 Snowkap — Sustainability — https://www.snowkap.com/
- 🎨 Powerweave Studio — https://www.powerweavestudio.com/
- 🧑‍💼 About Us & Leadership — https://www.powerweave.com/about-us/
- 🚀 Careers — https://www.powerweave.com/careers/

## Maintainers — Powerweave Skunkworks

- [Rajesh Patel](https://www.linkedin.com/in/rajesh-patel-7ba1164/)
- [Tarun Bhasin](https://www.linkedin.com/in/tarun-bhasin/)
- [Ayadi Mishra](https://www.linkedin.com/in/ayadimishra-climate-adaptation-and-ecosystem-restoration/)
- [Rahil Naik](https://www.linkedin.com/in/rahil-naik-b32244349/)

---
<sub><b>Keywords:</b> bandit · multi-armed-bandit · thompson-sampling · ucb1 · epsilon-greedy · exploration · allocation · ab-testing · Powerweave · Powerweave Skunkworks · AI R&D · open source · MIT · Python · forkable.</sub>

<!-- POWERWEAVE-SEO:END -->
