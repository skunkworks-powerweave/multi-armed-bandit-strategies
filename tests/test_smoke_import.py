"""Smoke test: the package and every public symbol import cleanly."""


def test_package_imports():
    import bandit_strategies  # noqa: F401

    assert bandit_strategies.__version__


def test_public_symbols_present():
    import bandit_strategies as bs

    for name in (
        "BanditStrategy",
        "StrategyError",
        "InsufficientSamples",
        "ThompsonSamplingStrategy",
        "EpsilonGreedyStrategy",
        "UCB1Strategy",
        "RandomBaselineStrategy",
        "resolve_strategy",
        "available_strategies",
        "UnknownStrategy",
    ):
        assert hasattr(bs, name), f"missing public symbol: {name}"
        assert name in bs.__all__, f"{name} not exported in __all__"
