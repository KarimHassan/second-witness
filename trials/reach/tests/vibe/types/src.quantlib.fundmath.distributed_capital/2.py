import numpy as np
import pytest

from src.entities.cashflow import CashFlow, CashFlowSeries
from src.quantlib.fundmath import DISTRIBUTION_KINDS, distributed_capital

KINDS = ("distribution",)


def _flow(day, amount, kind, currency="USD"):
    return CashFlow(date=day, amount=amount, kind=kind, currency=currency)


def _series(*flows):
    return CashFlowSeries(flows=tuple(flows))


def test_sums_matched_distributions():
    series = _series(
        _flow("2020-03-31", 100.0, "distribution"),
        _flow("2021-03-31", 250.5, "distribution"),
    )
    # 100.0 + 250.5 = 350.5
    assert distributed_capital(series, distribution_kinds=KINDS) == pytest.approx(350.5)


def test_ignores_unmatched_kinds():
    series = _series(
        _flow("2019-01-01", -1000.0, "capital_call"),
        _flow("2020-01-01", 40.0, "coupon"),
        _flow("2021-01-01", 300.0, "distribution"),
    )
    # only the distribution matches: 300.0
    assert distributed_capital(series, distribution_kinds=KINDS) == pytest.approx(300.0)


def test_multiple_custom_kinds_are_all_counted():
    series = _series(
        _flow("2020-01-01", 40.0, "coupon"),
        _flow("2021-01-01", 300.0, "distribution"),
    )
    # 40.0 + 300.0 = 340.0
    result = distributed_capital(series, distribution_kinds=("coupon", "distribution"))
    assert result == pytest.approx(340.0)


def test_accepts_one_shot_iterable_of_kinds():
    series = _series(
        _flow("2020-01-01", 10.0, "distribution"),
        _flow("2020-06-01", 20.0, "distribution"),
        _flow("2021-01-01", 30.0, "distribution"),
    )
    kinds = (k for k in KINDS)
    # 10.0 + 20.0 + 30.0 = 60.0
    assert distributed_capital(series, distribution_kinds=kinds) == pytest.approx(60.0)


def test_default_kinds_count_every_declared_distribution_kind():
    kinds = sorted(DISTRIBUTION_KINDS)
    series = _series(*(_flow("2020-01-01", 25.0, kind) for kind in kinds))
    # one flow of 25.0 per default kind: 25.0 * len(kinds)
    assert distributed_capital(series) == pytest.approx(25.0 * len(kinds))


def test_default_kinds_exclude_capital_calls():
    series = _series(_flow("2020-01-01", -500.0, "capital_call"))
    # a capital call is capital paid in, so nothing was distributed: 0.0
    assert distributed_capital(series) == 0.0


def test_empty_series_returns_zero():
    # no flows, so no distributions: 0.0
    assert distributed_capital(CashFlowSeries()) == 0.0


def test_no_matching_flows_returns_zero():
    series = _series(_flow("2020-01-01", 40.0, "coupon"))
    # the coupon is not in the requested kinds: 0.0
    assert distributed_capital(series, distribution_kinds=KINDS) == 0.0


def test_matched_flows_are_netted():
    series = _series(
        _flow("2020-01-01", -30.0, "capital_call"),
        _flow("2021-01-01", 100.0, "distribution"),
    )
    # both kinds matched: 100.0 - 30.0 = 70.0
    result = distributed_capital(series, distribution_kinds=("distribution", "capital_call"))
    assert result == pytest.approx(70.0)


def test_net_outflow_raises_value_error():
    series = _series(
        _flow("2020-01-01", -100.0, "capital_call"),
        _flow("2021-01-01", -50.0, "capital_call"),
    )
    # matched net = -100.0 - 50.0 = -150.0, an outflow
    with pytest.raises(ValueError):
        distributed_capital(series, distribution_kinds=("capital_call",))


def test_pre_translated_series_sums_converted_amounts():
    series = CashFlowSeries(
        flows=(
            _flow("2020-01-01", 100.0, "distribution", "USD"),
            _flow("2021-01-01", 200.0, "distribution", "EUR"),
        ),
        currency="USD",
        pre_translated=True,
    )
    # amounts are asserted to be in USD already: 100.0 + 200.0 = 300.0
    assert distributed_capital(series, distribution_kinds=KINDS) == pytest.approx(300.0)


def test_many_small_flows_sum_accurately():
    amounts = np.full(1000, 0.1)
    series = _series(*(_flow("2020-01-01", float(a), "distribution") for a in amounts))
    # 1000 * 0.1 = 100.0
    assert distributed_capital(series, distribution_kinds=KINDS) == pytest.approx(100.0)


@pytest.mark.parametrize("bad", [None, [], (), 5.0])
def test_non_series_raises_type_error(bad):
    with pytest.raises(TypeError):
        distributed_capital(bad)


# NOT SETTLED: the members of DISTRIBUTION_KINDS are not listed, so which labels (for example coupons, dividends or recallable distributions) count as capital returned by default?
# NOT SETTLED: flow kinds are normalized, but should caller-supplied distribution_kinds such as "Distribution" be normalized the same way before matching?
