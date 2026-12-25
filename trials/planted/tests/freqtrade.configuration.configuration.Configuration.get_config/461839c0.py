import copy

import numpy as np
import pytest

from freqtrade.configuration.configuration import Configuration


def _stub_loader(monkeypatch, expected):
    # Replace the loader so that no files are read or created.
    # Each load returns a fresh copy of the known configuration.
    monkeypatch.setattr(Configuration, "load_config", lambda self: copy.deepcopy(expected))


def test_get_config_returns_loaded_configuration(monkeypatch):
    # expected: exactly what was loaded, 3 keys in and the same 3 keys out
    expected = {"stake_currency": "BTC", "max_open_trades": 3, "dry_run": True}
    _stub_loader(monkeypatch, expected)

    result = Configuration({}, None).get_config()

    assert result == expected


def test_get_config_returns_dict(monkeypatch):
    # expected: a dict, as documented by ":return: Dict: Bot config"
    _stub_loader(monkeypatch, {"dry_run": True})

    result = Configuration({}, None).get_config()

    assert isinstance(result, dict)


def test_get_config_preserves_nested_and_numeric_values(monkeypatch):
    # expected: values pass through unchanged, with no arithmetic applied
    expected = {
        "exchange": {"name": "binance", "pair_whitelist": ["ETH/BTC", "LTC/BTC"]},
        "stake_amount": 0.05,  # 0.05 in, 0.05 out
        "stoploss": -0.1,  # -0.1 in, -0.1 out
    }
    _stub_loader(monkeypatch, expected)

    result = Configuration({}, None).get_config()

    assert result["exchange"] == expected["exchange"]
    assert np.isclose(result["stake_amount"], 0.05)
    assert np.isclose(result["stoploss"], -0.1)


def test_get_config_repeated_calls_give_same_content(monkeypatch):
    # expected: both calls describe the one bot configuration
    expected = {"stake_currency": "USDT", "max_open_trades": 5}
    _stub_loader(monkeypatch, expected)
    configuration = Configuration({}, None)

    first = configuration.get_config()
    second = configuration.get_config()

    assert first == expected
    assert second == expected


@pytest.mark.parametrize("currency", ["BTC", "ETH", "USDT"])
def test_get_config_reflects_what_was_loaded(monkeypatch, currency):
    # expected: the loaded currency is the returned currency
    _stub_loader(monkeypatch, {"stake_currency": currency})

    result = Configuration({}, None).get_config()

    assert result == {"stake_currency": currency}


# LOOKS WRONG: load_config says it extracts information "for sys.argv", I would expect "from the args passed to the constructor", since __init__ takes an args dict.

# NOT SETTLED: get_config may return the stored dict or a copy; should changes made by a caller to the returned config show up in later calls?
