import numpy as np
import pandas as pd
import pytest

from pyet.temperature import romanenko

# The documented equation has unbalanced parentheses. These tests use
# PET = k * (1 + Tmean/25)**2 * (1 - ea/es), which matches the (25 + T)**2 form
# of Romanenko's equation. With only mean RH, ea/es = rh/100.


def daily(values):
    index = pd.date_range("2001-01-01", periods=len(values), freq="D")
    return pd.Series(values, index=index, dtype=float)


@pytest.mark.parametrize(
    "tmean, rh, expected",
    [
        (25.0, 50.0, 9.0),    # 4.5 * (1 + 1)^2 * 0.5 = 4.5 * 4 * 0.5
        (0.0, 0.0, 4.5),      # 4.5 * 1^2 * 1
        (12.5, 60.0, 4.05),   # 4.5 * 1.5^2 * 0.4 = 4.5 * 2.25 * 0.4
        (10.0, 30.0, 6.174),  # 4.5 * 1.4^2 * 0.7 = 4.5 * 1.96 * 0.7
        (-5.0, 80.0, 0.576),  # 4.5 * 0.8^2 * 0.2 = 4.5 * 0.64 * 0.2
    ],
)
def test_series_values_with_default_k(tmean, rh, expected):
    result = romanenko(daily([tmean]), daily([rh]))
    assert result.iloc[0] == pytest.approx(expected, rel=1e-6)


def test_float_input():
    # 4.5 * (1 + 25/25)^2 * (1 - 0.5) = 9.0
    assert romanenko(25.0, 50.0) == pytest.approx(9.0, rel=1e-6)


def test_saturated_air_gives_zero():
    # 4.5 * 1.8^2 * (1 - 1) = 0
    result = romanenko(daily([20.0]), daily([100.0]))
    assert result.iloc[0] == pytest.approx(0.0, abs=1e-10)


def test_custom_k():
    # 2 * (1 + 25/25)^2 * (1 - 0.75) = 2 * 4 * 0.25 = 2.0
    result = romanenko(daily([25.0]), daily([75.0]), k=2.0)
    assert result.iloc[0] == pytest.approx(2.0, rel=1e-6)


def test_series_is_elementwise_and_keeps_index():
    tmean = daily([0.0, 12.5, 25.0])
    rh = daily([0.0, 60.0, 50.0])
    result = romanenko(tmean, rh)
    assert isinstance(result, pd.Series)
    assert result.index.equals(tmean.index)
    # 4.5*1*1 = 4.5; 4.5*2.25*0.4 = 4.05; 4.5*4*0.5 = 9.0
    np.testing.assert_allclose(result.to_numpy(), [4.5, 4.05, 9.0], rtol=1e-6)


def test_negative_values_are_clipped_by_default():
    # RH of 110 % is used only to force a negative value:
    # 4.5 * 4 * (1 - 1.1) = -1.8, clipped to 0
    result = romanenko(daily([25.0]), daily([110.0]))
    assert result.iloc[0] == pytest.approx(0.0, abs=1e-10)


def test_negative_values_are_kept_without_clipping():
    # 4.5 * 4 * (1 - 1.1) = -1.8
    result = romanenko(daily([25.0]), daily([110.0]), clip_zero=False)
    assert result.iloc[0] == pytest.approx(-1.8, rel=1e-6)


def test_equal_temperature_extremes_use_mean_of_rh_extremes():
    # tmax = tmin = tmean, so es = e0(25) and
    # ea = e0(25) * (0.7 + 0.3) / 2, giving ea/es = 0.5
    # 4.5 * 4 * 0.5 = 9.0
    result = romanenko(
        daily([25.0]),
        daily([50.0]),
        tmax=daily([25.0]),
        tmin=daily([25.0]),
        rhmax=daily([70.0]),
        rhmin=daily([30.0]),
    )
    assert result.iloc[0] == pytest.approx(9.0, rel=1e-6)


# LOOKS WRONG: the equation is given as k(1 + (T/25)^2 (1 - ea/es), I would expect k(1 + T/25)^2 (1 - ea/es), because the parentheses are unbalanced and Romanenko's form squares (25 + T).
# LOOKS WRONG: the default k=4.5 with output in mm d-1, I would expect about 3.7 if it derives from 0.0018(25 + T)^2(100 - rh) in mm per month (as I recall the source), since 0.0018*625*100 = 112.5 mm per month.
# NOT SETTLED: how ea/es is formed when tmax differs from tmin and rhmax/rhmin are given, and whether these override rh; which vapour pressure formulation should be used?
