from datetime import datetime, timezone

import pytest

from freqtrade.plugins.protections.low_profit_pairs import LowProfitPairs


PROTECTION_CONFIGS = [
    {
        "method": "LowProfitPairs",
        "lookback_period_candles": 12,
        "trade_limit": 2,
        "stop_duration_candles": 6,
        "required_profit": 0.02,
    },
    {
        "method": "LowProfitPairs",
        "lookback_period": 120,
        "trade_limit": 4,
        "stop_duration": 60,
        "required_profit": -0.05,
        "only_per_pair": False,
    },
]


def make_protection(protection_config):
    return LowProfitPairs({"timeframe": "5m"}, dict(protection_config))


@pytest.mark.parametrize("protection_config", PROTECTION_CONFIGS)
def test_short_desc_returns_string(protection_config):
    result = make_protection(protection_config).short_desc()

    # The documented result is a description, so it must be text.
    assert isinstance(result, str)


@pytest.mark.parametrize("protection_config", PROTECTION_CONFIGS)
def test_short_desc_is_not_blank(protection_config):
    result = make_protection(protection_config).short_desc()

    # A description used in a startup message needs at least 1 visible character.
    assert len(result.strip()) > 0


@pytest.mark.parametrize("protection_config", PROTECTION_CONFIGS)
def test_short_desc_is_stable_across_calls(protection_config):
    protection = make_protection(protection_config)

    first = protection.short_desc()
    second = protection.short_desc()

    # Same object and same configuration: the description is the same.
    assert second == first


@pytest.mark.parametrize("protection_config", PROTECTION_CONFIGS)
def test_short_desc_matches_for_identical_configurations(protection_config):
    first = make_protection(protection_config).short_desc()
    second = make_protection(protection_config).short_desc()

    # Identical configurations describe the same protection.
    assert second == first


# NOT SETTLED: the content and format of the short description are not stated; which details (such as protection name, required profit, trade limit, lookback or stop duration) must it contain, and how should they be written?
