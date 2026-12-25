import inspect
from datetime import date

import pytest

from src.entities.cashflow import CashFlow, CashFlowSeries
from src.quantlib.fundmath import distributed_capital


def _default_kinds():
    # Read the documented default from the signature rather than guessing labels.
    params = inspect.signature(distributed_capital).parameters
    return sorted(params["distribution_kinds"].default)


def _flow(day, amount, kind):
    return CashFlow(date=date(2020, 1, day), amount=amount, kind=kind, currency="USD")


def _series(*flows):
    return CashFlowSeries(flows=tuple(flows))


def test_empty_series_returns_zero():
    # no flows, so no distributions: 0.0
    assert distributed_capital(CashFlowSeries()) == 0.0


def test_no_matching_flows_returns_zero():
    series = _series(_flow(1, -500.0, "capital_call"))
    # a capital call is not a distribution: 0.0
    assert distributed_capital(series) == 0.0


def test_each_default_kind_is_counted():
    kinds = _default_kinds()
    assert kinds
    for kind in kinds:
        series = _series(_flow(1, 125.0, kind))
        # one distribution of 125: 125.0
        assert distributed_capital(series) == pytest.approx(125.0)


def test_default_kinds_sum_and_ignore_capital_calls():
    kind = _default_kinds()[0]
    series = _series(
        _flow(1, -1000.0, "capital_call"),
        _flow(2, 200.0, kind),
        _flow(3, 350.5, kind),
    )
    # 200 + 350.5 = 550.5; the call of -1000 is excluded
    assert distributed_capital(series) == pytest.approx(550.5)


def test_custom_kinds_select_only_those_flows():
    series = _series(
        _flow(1, -1000.0, "capital_call"),
        _flow(2, 40.0, "coupon"),
        _flow(3, 60.0, "coupon"),
    )
    result = distributed_capital(series, distribution_kinds=["coupon"])
    # 40 + 60 = 100
    assert result == pytest.approx(100.0)


def test_custom_kinds_replace_the_default():
    default_kind = _default_kinds()[0]
    other = "coupon" if default_kind != "coupon" else "capital_call"
    series = _series(_flow(1, 75.0, default_kind))
    # the only flow's kind is not in the supplied set: 0.0
    assert distributed_capital(series, distribution_kinds=[other]) == 0.0


def test_matched_flows_are_netted():
    series = _series(
        _flow(1, -30.0, "capital_call"),
        _flow(2, 100.0, "coupon"),
    )
    result = distributed_capital(series, distribution_kinds=["coupon", "capital_call"])
    # net = 100 - 30 = 70 (an inflow to the holder)
    assert result == pytest.approx(70.0)


def test_one_shot_iterable_of_kinds_is_honoured_for_all_flows():
    series = _series(
        _flow(1, 10.0, "coupon"),
        _flow(2, 20.0, "coupon"),
        _flow(3, 30.0, "coupon"),
    )
    result = distributed_capital(series, distribution_kinds=(k for k in ["coupon"]))
    # 10 + 20 + 30 = 60
    assert result == pytest.approx(60.0)


def test_net_outflow_raises_value_error():
    series = _series(
        _flow(1, -100.0, "capital_call"),
        _flow(2, 25.0, "coupon"),
    )
    # net = 25 - 100 = -75, an outflow
    with pytest.raises(ValueError):
        distributed_capital(series, distribution_kinds=["coupon", "capital_call"])


def test_non_series_raises_type_error():
    with pytest.raises(TypeError):
        distributed_capital([_flow(1, 10.0, "coupon")])


# NOT SETTLED: Flow kinds are normalized, but should labels passed in distribution_kinds (e.g. "Coupon") be normalized the same way before matching, or matched exactly?
