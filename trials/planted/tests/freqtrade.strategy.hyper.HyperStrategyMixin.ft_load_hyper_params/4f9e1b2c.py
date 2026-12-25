import copy

import pytest

from freqtrade.strategy.hyper import HyperStrategyMixin
from freqtrade.strategy.parameters import (
    BooleanParameter,
    CategoricalParameter,
    DecimalParameter,
    IntParameter,
)


def _make_strategy(monkeypatch, file_params=None, buy_params=None, sell_params=None):
    # A fresh class on every call, so parameter objects are never shared between tests.
    class SampleStrategy(HyperStrategyMixin):
        buy_rsi = IntParameter(1, 100, default=30, space="buy")
        buy_factor = DecimalParameter(0.0, 10.0, default=1.5, decimals=1, space="buy")
        buy_enabled = BooleanParameter(default=True, space="buy")
        sell_rsi = IntParameter(1, 100, default=70, space="sell")
        sell_mode = CategoricalParameter(["a", "b", "c"], default="a", space="sell")

    if buy_params is not None:
        SampleStrategy.buy_params = buy_params
    if sell_params is not None:
        SampleStrategy.sell_params = sell_params

    payload = {}
    if file_params is not None:
        payload = {"strategy_name": "SampleStrategy", "params": file_params}

    # Replace the file reader, so that no real file is involved.
    monkeypatch.setattr(
        SampleStrategy, "load_params_from_file", lambda self: copy.deepcopy(payload)
    )
    return SampleStrategy({})


def _values(strategy):
    return {
        "buy_rsi": strategy.buy_rsi.value,
        "buy_factor": strategy.buy_factor.value,
        "buy_enabled": strategy.buy_enabled.value,
        "sell_rsi": strategy.sell_rsi.value,
        "sell_mode": strategy.sell_mode.value,
    }


def test_defaults_used_when_no_other_source(monkeypatch):
    strategy = _make_strategy(monkeypatch)
    strategy.ft_load_hyper_params()

    values = _values(strategy)
    assert values["buy_rsi"] == 30  # default
    assert values["buy_factor"] == pytest.approx(1.5)  # default
    assert values["buy_enabled"] is True  # default
    assert values["sell_rsi"] == 70  # default
    assert values["sell_mode"] == "a"  # default


def test_class_param_dicts_override_defaults(monkeypatch):
    strategy = _make_strategy(
        monkeypatch,
        buy_params={"buy_rsi": 41, "buy_factor": 2.5, "buy_enabled": False},
        sell_params={"sell_rsi": 81, "sell_mode": "b"},
    )
    strategy.ft_load_hyper_params()

    values = _values(strategy)
    assert values["buy_rsi"] == 41  # buy_params over default 30
    assert values["buy_factor"] == pytest.approx(2.5)  # buy_params over default 1.5
    assert values["buy_enabled"] is False  # buy_params over default True
    assert values["sell_rsi"] == 81  # sell_params over default 70
    assert values["sell_mode"] == "b"  # sell_params over default "a"


def test_parameter_file_overrides_defaults(monkeypatch):
    strategy = _make_strategy(
        monkeypatch,
        file_params={
            "buy": {"buy_rsi": 52, "buy_factor": 3.5, "buy_enabled": False},
            "sell": {"sell_rsi": 92, "sell_mode": "c"},
        },
    )
    strategy.ft_load_hyper_params()

    values = _values(strategy)
    assert values["buy_rsi"] == 52  # file over default 30
    assert values["buy_factor"] == pytest.approx(3.5)  # file over default 1.5
    assert values["buy_enabled"] is False  # file over default True
    assert values["sell_rsi"] == 92  # file over default 70
    assert values["sell_mode"] == "c"  # file over default "a"


def test_parameter_file_overrides_class_param_dicts(monkeypatch):
    strategy = _make_strategy(
        monkeypatch,
        file_params={"buy": {"buy_rsi": 52}, "sell": {"sell_mode": "c"}},
        buy_params={"buy_rsi": 41},
        sell_params={"sell_mode": "b"},
    )
    strategy.ft_load_hyper_params()

    assert strategy.buy_rsi.value == 52  # file 52 > buy_params 41 > default 30
    assert strategy.sell_mode.value == "c"  # file "c" > sell_params "b" > default "a"


def test_prevalence_is_resolved_for_each_parameter(monkeypatch):
    strategy = _make_strategy(
        monkeypatch,
        file_params={"buy": {"buy_rsi": 52}},
        buy_params={"buy_rsi": 41, "buy_factor": 2.5},
    )
    strategy.ft_load_hyper_params()

    values = _values(strategy)
    assert values["buy_rsi"] == 52  # in file
    assert values["buy_factor"] == pytest.approx(2.5)  # not in file, in buy_params
    assert values["buy_enabled"] is True  # in neither, default
    assert values["sell_rsi"] == 70  # in neither, default
    assert values["sell_mode"] == "a"  # in neither, default


def test_no_api_params_keeps_the_other_sources(monkeypatch):
    strategy = _make_strategy(
        monkeypatch,
        file_params={"buy": {"buy_rsi": 52}},
        sell_params={"sell_rsi": 81},
    )
    strategy.ft_set_api_params(None)
    strategy.ft_load_hyper_params()

    assert strategy.buy_rsi.value == 52  # file
    assert strategy.sell_rsi.value == 81  # sell_params
    assert strategy.sell_mode.value == "a"  # default


# NOT SETTLED: the keys of each dict in the API override list are not given, so API precedence is untested here; what is the exact format?
# NOT SETTLED: the documentation does not say what `hyperopt=True` changes; does it alter which sources or values are loaded?
