import datetime as dt

import numpy as np
import pytest

from src.entities.cashflow import CashFlow, CashFlowSeries
from src.quantlib.fundmath import preferred_return_amount


def _call(date, amount=1_000_000.0):
    # Positive is into the holder, so capital paid in by an LP is negative.
    return CashFlow(date=date, amount=-amount, kind="capital_call", currency="USD")


def _series(*flows):
    return CashFlowSeries(flows=tuple(flows), currency="USD")


def _amount(series, **kwargs):
    params = {"rate": 0.08, "compounding": "compound", "days_per_year": 365.0}
    params.update(kwargs)
    return preferred_return_amount(series, **params)


def test_compound_one_year():
    result = _amount(_series(_call(dt.date(2021, 1, 1))), as_of=dt.date(2022, 1, 1))
    # 365 days / 365 = 1 year; 1_000_000 * (1.08**1 - 1) = 80_000
    assert result == pytest.approx(80_000.0)


def test_compound_two_years():
    result = _amount(_series(_call(dt.date(2021, 1, 1))), as_of=dt.date(2023, 1, 1))
    # 730 / 365 = 2 years; 1_000_000 * (1.08**2 - 1) = 166_400
    assert result == pytest.approx(166_400.0)


def test_simple_two_years():
    result = _amount(
        _series(_call(dt.date(2021, 1, 1))),
        as_of=dt.date(2023, 1, 1),
        compounding="simple",
    )
    # 1_000_000 * 0.08 * 2 = 160_000
    assert result == pytest.approx(160_000.0)


def test_simple_partial_year():
    result = _amount(
        _series(_call(dt.date(2021, 1, 1))),
        as_of=dt.date(2021, 3, 15),
        compounding="simple",
    )
    # 73 days / 365 = 0.2; 1_000_000 * 0.08 * 0.2 = 16_000
    assert result == pytest.approx(16_000.0)


def test_compound_partial_year():
    result = _amount(_series(_call(dt.date(2021, 1, 1))), as_of=dt.date(2021, 3, 15))
    # 73 / 365 = 0.2; 1_000_000 * (1.08**0.2 - 1)
    assert result == pytest.approx(1_000_000.0 * (1.08**0.2 - 1.0))


@pytest.mark.parametrize(
    "compounding, expected",
    [
        # 600_000*(1.08**2 - 1) + 400_000*(1.08**1 - 1) = 99_840 + 32_000
        ("compound", 131_840.0),
        # 600_000*0.08*2 + 400_000*0.08*1 = 96_000 + 32_000
        ("simple", 128_000.0),
    ],
)
def test_each_contribution_accrues_from_own_date(compounding, expected):
    series = _series(
        _call(dt.date(2021, 1, 1), 600_000.0),
        _call(dt.date(2022, 1, 1), 400_000.0),
    )
    result = _amount(series, as_of=dt.date(2023, 1, 1), compounding=compounding)
    assert result == pytest.approx(expected)


def test_days_per_year_sets_year_fraction():
    result = _amount(
        _series(_call(dt.date(2021, 1, 1))),
        as_of=dt.date(2022, 1, 1),
        compounding="simple",
        days_per_year=360.0,
    )
    # 1_000_000 * 0.08 * 365/360 = 81_111.111...
    assert result == pytest.approx(1_000_000.0 * 0.08 * 365.0 / 360.0)


def test_as_of_omitted_uses_latest_contribution_date():
    series = _series(
        _call(dt.date(2021, 1, 1), 600_000.0),
        _call(dt.date(2022, 1, 1), 400_000.0),
    )
    # 600_000 * 0.08 * 1 + 400_000 * 0.08 * 0 = 48_000
    assert _amount(series) == pytest.approx(48_000.0)


def test_as_of_omitted_uses_latest_flow_of_any_kind():
    # The distribution is negligibly small; it serves to set the latest date.
    distribution = CashFlow(
        date=dt.date(2022, 1, 1), amount=1e-6, kind="distribution", currency="USD"
    )
    series = _series(_call(dt.date(2021, 1, 1)), distribution)
    # 1_000_000 * (1.08 - 1) = 80_000
    assert _amount(series) == pytest.approx(80_000.0)


@pytest.mark.parametrize(
    "as_of",
    [dt.date(2022, 1, 1), dt.datetime(2022, 1, 1, 0, 0), "2022-01-01"],
)
def test_as_of_accepted_forms(as_of):
    result = _amount(_series(_call(dt.date(2021, 1, 1))), as_of=as_of)
    # 1_000_000 * (1.08 - 1) = 80_000
    assert result == pytest.approx(80_000.0)


def test_result_is_positive_and_excludes_capital():
    result = _amount(_series(_call(dt.date(2021, 1, 1))), as_of=dt.date(2022, 1, 1))
    # Return only: +80_000, not -80_000 and not 1_080_000
    assert result > 0
    assert np.isclose(result, 80_000.0)


def test_zero_rate_gives_zero():
    result = _amount(
        _series(_call(dt.date(2021, 1, 1))), as_of=dt.date(2023, 1, 1), rate=0.0
    )
    # 1_000_000 * ((1 + 0)**2 - 1) = 0
    assert result == pytest.approx(0.0)


def test_nothing_drawn_for_selected_kinds():
    result = _amount(
        _series(_call(dt.date(2021, 1, 1))),
        as_of=dt.date(2022, 1, 1),
        contribution_kinds=("distribution",),
    )
    # No flow counts as capital in, so nothing has been drawn
    assert result == 0.0


def test_empty_series_with_as_of_gives_zero():
    # Nothing drawn
    assert _amount(_series(), as_of=dt.date(2022, 1, 1)) == 0.0


def test_empty_series_without_as_of_raises():
    with pytest.raises(ValueError):
        _amount(_series())


@pytest.mark.parametrize("rate", [-0.01, float("nan"), float("inf")])
def test_invalid_rate_raises(rate):
    with pytest.raises(ValueError):
        _amount(
            _series(_call(dt.date(2021, 1, 1))), as_of=dt.date(2022, 1, 1), rate=rate
        )


def test_unknown_compounding_raises():
    with pytest.raises(ValueError):
        _amount(
            _series(_call(dt.date(2021, 1, 1))),
            as_of=dt.date(2022, 1, 1),
            compounding="not_a_convention",
        )


def test_as_of_before_a_contribution_raises():
    series = _series(_call(dt.date(2021, 1, 1)), _call(dt.date(2023, 1, 1)))
    with pytest.raises(ValueError):
        _amount(series, as_of=dt.date(2022, 1, 1))


def test_non_series_raises_type_error():
    with pytest.raises(TypeError):
        _amount([_call(dt.date(2021, 1, 1))], as_of=dt.date(2022, 1, 1))


# NOT SETTLED: effect of distributions on the hurdle. Do earlier distributions reduce the accruing capital or the preferred return still owed, and in what order?
# NOT SETTLED: the values of DEFAULT_PREFERRED_COMPOUNDING and DEFAULT_DAYS_PER_YEAR are not given. Which convention and day basis apply when they are omitted?
