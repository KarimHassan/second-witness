import numpy as np
import pandas as pd
import pytest

from pyet.temperature import romanenko


def daily(values):
    return pd.Series(
        values,
        index=pd.date_range("2001-06-01", periods=len(values), freq="D"),
        dtype=float,
    )


def check_series(result, expected, index):
    assert isinstance(result, pd.Series)
    assert result.index.equals(index)
    np.testing.assert_allclose(result.to_numpy(), expected, rtol=1e-6, atol=1e-9)


# The documented equation has unbalanced parentheses. These tests use
# k * (1 + T/25)**2 * (1 - ea/es), which follows Romanenko's (25 + T)**2 term.
# With only mean relative humidity, ea/es = rh/100.


@pytest.mark.parametrize(
    "tmean, rh, expected",
    [
        (25.0, 50.0, 9.0),    # 4.5 * (1 + 1)^2 * (1 - 0.50) = 4.5 * 4 * 0.5
        (0.0, 0.0, 4.5),      # 4.5 * (1 + 0)^2 * (1 - 0) = 4.5
        (12.5, 60.0, 4.05),   # 4.5 * 1.5^2 * 0.4 = 4.5 * 2.25 * 0.4
        (-5.0, 80.0, 0.576),  # 4.5 * 0.8^2 * 0.2 = 4.5 * 0.64 * 0.2
    ],
)
def test_series_default_k(tmean, rh, expected):
    t = daily([tmean])
    result = romanenko(t, daily([rh]))
    check_series(result, [expected], t.index)


def test_series_multiple_days():
    t = daily([0.0, 12.5, 25.0])
    result = romanenko(t, daily([0.0, 60.0, 50.0]))
    # 4.5*1*1 = 4.5; 4.5*2.25*0.4 = 4.05; 4.5*4*0.5 = 9.0
    check_series(result, [4.5, 4.05, 9.0], t.index)


def test_float_inputs():
    result = romanenko(25.0, 50.0)
    # 4.5 * 4 * 0.5 = 9.0
    assert result == pytest.approx(9.0)


def test_custom_k():
    t = daily([25.0])
    result = romanenko(t, daily([75.0]), k=3.0)
    # 3.0 * 4 * (1 - 0.75) = 3.0
    check_series(result, [3.0], t.index)


def test_saturated_air_gives_zero():
    t = daily([-10.0, 20.0, 35.0])
    result = romanenko(t, daily([100.0, 100.0, 100.0]))
    # 1 - ea/es = 1 - 1 = 0
    check_series(result, [0.0, 0.0, 0.0], t.index)


def test_clip_zero_default_replaces_negative_values():
    t = daily([25.0, 25.0])
    result = romanenko(t, daily([110.0, 50.0]))
    # 4.5*4*(1 - 1.1) = -1.8, clipped to 0; 4.5*4*0.5 = 9.0
    check_series(result, [0.0, 9.0], t.index)


def test_clip_zero_false_keeps_negative_values():
    t = daily([25.0, 25.0])
    result = romanenko(t, daily([110.0, 50.0]), clip_zero=False)
    # 4.5*4*(1 - 1.1) = -1.8; 4.5*4*0.5 = 9.0
    check_series(result, [-1.8, 9.0], t.index)


def test_temperature_extremes_do_not_change_ratio_from_mean_rh():
    t = daily([25.0])
    result = romanenko(t, daily([50.0]), tmax=daily([32.0]), tmin=daily([18.0]))
    # ea = 0.50 * es, so ea/es = 0.50; 4.5 * 4 * 0.5 = 9.0
    check_series(result, [9.0], t.index)


def test_constant_temperature_and_humidity_extremes_match_means():
    t = daily([25.0])
    rh = daily([50.0])
    result = romanenko(t, rh, tmax=t, tmin=t, rhmax=rh, rhmin=rh)
    # No diurnal variation: ea/es = 0.50; 4.5 * 4 * 0.5 = 9.0
    check_series(result, [9.0], t.index)


# LOOKS WRONG: the equation is written k(1 + (T/25)^2 (1 - ea/es), with an unclosed parenthesis; I would expect k(1 + T/25)^2 (1 - ea/es), because Romanenko's term is (25 + T)^2 and the other reading, k(1 + (T/25)^2), gives different values.
# LOOKS WRONG: the default k=4.5 is given for output in mm/d; I would expect about 3.7, because the monthly form 0.0018(25 + T)^2(100 - RH) equals 112.5(1 + T/25)^2(1 - RH/100) mm/month, so check k against the cited source.

# NOT SETTLED: how ea and es are formed from tmax, tmin, rhmax and rhmin, and their priority over rh, is unstated; should they follow FAO-56 (saturation pressures at tmax and tmin), and which humidity input wins?
