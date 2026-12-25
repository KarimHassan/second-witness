import datetime as dt

import pytest

# ASSUMPTION, not given in the documentation and not checked against the source:
# CashFlowSeries takes an iterable of CashFlow(date, amount, kind), both are
# importable from fundmath, and positive amounts are inflows to the investor.
# If construction fails, fix `_series`; that failure says nothing about
# distributed_capital itself.
from src.quantlib.fundmath import (
    DISTRIBUTION_KINDS,
    CashFlow,
    CashFlowSeries,
    distributed_capital,
)

KINDS = sorted(DISTRIBUTION_KINDS)
DIST = KINDS[0]
OTHER = "contribution"


def _series(*flows):
    return CashFlowSeries(
        [
            CashFlow(date=dt.date(2020 + i, 1, 1), amount=amount, kind=kind)
            for i, (amount, kind) in enumerate(flows)
        ]
    )


def test_single_distribution():
    result = distributed_capital(_series((100.0, DIST)))
    assert result == pytest.approx(100.0)  # one flow of 100


def test_multiple_distributions_are_summed():
    series = _series((100.0, DIST), (250.5, DIST), (49.5, DIST))
    assert distributed_capital(series) == pytest.approx(400.0)  # 100 + 250.5 + 49.5


def test_every_default_kind_is_counted():
    series = _series(*[(10.0, kind) for kind in KINDS])
    assert distributed_capital(series) == pytest.approx(10.0 * len(KINDS))  # 10 per kind


def test_unmatched_flows_are_ignored():
    assert OTHER not in DISTRIBUTION_KINDS
    series = _series((-500.0, OTHER), (120.0, DIST), (-200.0, OTHER), (80.0, DIST))
    assert distributed_capital(series) == pytest.approx(200.0)  # 120 + 80


def test_no_distributions_returns_zero():
    result = distributed_capital(_series((-500.0, OTHER), (-100.0, OTHER)))
    assert result == 0.0  # no matched flows
    assert isinstance(result, float)


def test_reversal_is_netted_when_total_is_inflow():
    series = _series((300.0, DIST), (-50.0, DIST))
    assert distributed_capital(series) == pytest.approx(250.0)  # 300 - 50


def test_matched_flows_netting_to_outflow_raise():
    series = _series((100.0, DIST), (-150.0, DIST))  # 100 - 150 = -50
    with pytest.raises(ValueError):
        distributed_capital(series)


def test_custom_kinds_replace_default():
    series = _series((100.0, DIST))
    result = distributed_capital(series, distribution_kinds=["unused_label"])
    assert result == 0.0  # the only flow is not matched


def test_custom_kinds_select_flows_that_net_to_outflow():
    series = _series((-500.0, OTHER), (100.0, DIST))
    with pytest.raises(ValueError):
        distributed_capital(series, distribution_kinds=[OTHER])  # matched net = -500


def test_custom_kinds_accept_a_generator():
    series = _series((-500.0, OTHER), (75.0, DIST), (25.0, DIST))
    result = distributed_capital(series, distribution_kinds=(k for k in [DIST]))
    assert result == pytest.approx(100.0)  # 75 + 25


@pytest.mark.parametrize("bad", [None, [100.0, 200.0], "distribution", 100.0])
def test_non_series_raises_type_error(bad):
    with pytest.raises(TypeError):
        distributed_capital(bad)


# NOT SETTLED: the documentation does not say which sign of a cash flow amount is an outflow (these tests assume negative), so is a positive amount money paid to the investor?
