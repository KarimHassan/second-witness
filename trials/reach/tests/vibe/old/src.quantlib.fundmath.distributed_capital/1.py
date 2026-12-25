import datetime as dt
import sys

import numpy as np
import pytest

from src.quantlib import fundmath
from src.quantlib.fundmath import (
    DISTRIBUTION_KINDS,
    CashFlowSeries,
    distributed_capital,
)

# Sign convention used throughout: positive = paid to the investor (inflow),
# negative = paid by the investor (outflow).
DIST = sorted(DISTRIBUTION_KINDS)[0]
OTHER = "contribution"


def make_series(rows):
    """Build a CashFlowSeries from (amount, kind) pairs.

    The constructor is not documented in what these tests were written from,
    so the two usual layouts are tried. A failure here is a test setup problem,
    not evidence about distributed_capital.
    """
    dates = [dt.date(2020 + i, 1, 15) for i in range(len(rows))]
    amounts = [amount for amount, _ in rows]
    kinds = [kind for _, kind in rows]
    module = sys.modules[CashFlowSeries.__module__]
    flow_type = getattr(fundmath, "CashFlow", getattr(module, "CashFlow", None))

    errors = []
    if flow_type is not None:
        try:
            return CashFlowSeries(
                [flow_type(date=d, amount=a, kind=k) for d, a, k in zip(dates, amounts, kinds)]
            )
        except (TypeError, AttributeError) as exc:
            errors.append(repr(exc))
    try:
        return CashFlowSeries(dates=dates, amounts=amounts, kinds=kinds)
    except (TypeError, AttributeError) as exc:
        errors.append(repr(exc))
    raise RuntimeError(f"test setup could not build CashFlowSeries: {errors}")


def test_sums_distributions_and_ignores_other_kinds():
    series = make_series([(-500.0, OTHER), (120.0, DIST), (230.5, DIST)])
    # 120 + 230.5 = 350.5; the -500 contribution is not matched
    assert distributed_capital(series) == pytest.approx(350.5)


def test_every_default_kind_is_counted():
    kinds = sorted(DISTRIBUTION_KINDS)
    series = make_series([(10.0 * (i + 1), kind) for i, kind in enumerate(kinds)])
    n = len(kinds)
    # 10 * (1 + 2 + ... + n) = 5 * n * (n + 1)
    assert distributed_capital(series) == pytest.approx(5.0 * n * (n + 1))


def test_returns_positive_float():
    result = distributed_capital(make_series([(75.0, DIST)]))
    assert isinstance(result, float)
    # single distribution of 75
    assert result == pytest.approx(75.0)


def test_no_distributions_returns_zero():
    series = make_series([(-100.0, OTHER), (-50.0, OTHER)])
    # no matched flows -> 0.0
    assert distributed_capital(series) == 0.0


def test_reversal_is_netted_against_distributions():
    series = make_series([(100.0, DIST), (-30.0, DIST), (50.0, DIST)])
    # net = 100 - 30 + 50 = 120 (not the gross 180)
    assert distributed_capital(series) == pytest.approx(120.0)


def test_net_outflow_raises_value_error():
    series = make_series([(20.0, DIST), (-80.0, DIST)])
    # net = 20 - 80 = -60, an outflow
    with pytest.raises(ValueError):
        distributed_capital(series)


def test_custom_kinds_replace_default():
    series = make_series([(40.0, OTHER), (999.0, DIST)])
    # only OTHER is matched: 40
    assert distributed_capital(series, distribution_kinds=[OTHER]) == pytest.approx(40.0)


def test_custom_kinds_accepts_one_shot_iterable():
    series = make_series([(15.0, DIST), (25.0, DIST)])
    kinds = (kind for kind in [DIST])
    # 15 + 25 = 40; a generator is a valid Iterable[str]
    assert distributed_capital(series, distribution_kinds=kinds) == pytest.approx(40.0)


def test_many_small_distributions():
    amounts = np.full(10, 0.1)
    series = make_series([(float(a), DIST) for a in amounts])
    # 10 * 0.1 = 1.0
    assert distributed_capital(series) == pytest.approx(1.0)


@pytest.mark.parametrize("bad", [None, [100.0, 200.0], 5.0])
def test_non_series_raises_type_error(bad):
    with pytest.raises(TypeError):
        distributed_capital(bad)


# NOT SETTLED: the sign of an outflow is not stated (these tests take negative as money paid by the investor); which sign does CashFlowSeries use for distributions?
