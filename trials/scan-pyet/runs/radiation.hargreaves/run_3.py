import numpy as np
import pandas as pd
import pytest

from pyet.radiation import hargreaves

# Shared case: lat = -0.35 rad, 3 September 2015 (day of year J = 246).
# Extraterrestrial radiation from FAO-56 eqs. 21-25:
#   dr    = 1 + 0.033*cos(2*pi*246/365)                  = 0.98483
#   delta = 0.409*sin(2*pi*246/365 - 1.39)               = 0.11964 rad
#   ws    = arccos(-tan(-0.35)*tan(0.11964))             = 1.52690 rad
#   Ra    = (24*60/pi)*0.0820*dr*(ws*sin(lat)*sin(delta)
#           + cos(lat)*cos(delta)*sin(ws))
#         = 37.58603*0.98483*(-0.06249 + 0.93176)        = 32.177 MJ m-2 d-1
# lambda = 2.45 MJ kg-1 (at 20 degC, 2.501 - 0.002361*20 = 2.454, 0.16 % apart)
# Ra/lambda = 32.177/2.45                                = 13.1333 mm d-1
LAT = -0.35
RTOL = 5e-3


def series(values, start="2015-09-03"):
    index = pd.date_range(start, periods=len(values), freq="D")
    return pd.Series(values, index=index, dtype=float)


def run(tmean, tmax, tmin, **kwargs):
    return hargreaves(series([tmean]), series([tmax]), series([tmin]), LAT, **kwargs)


def test_method0_matches_equation_with_explicit_k():
    # 0.0023 * 13.1333 * (20 + 17.8) * sqrt(26 - 14)
    # = 0.0023 * 13.1333 * 37.8 * 3.46410 = 3.9554
    result = run(20, 26, 14, k=0.0023, method=0)
    assert result.iloc[0] == pytest.approx(3.9554, rel=RTOL)


def test_method1_matches_equation_with_default_k():
    # chs = 0.00185*12**2 - 0.0433*12 + 0.4023 = 0.1491
    # 0.1491 * 0.0135 * 13.1333 * 37.8 * sqrt(12) = 3.4615
    result = run(20, 26, 14, method=1)
    assert result.iloc[0] == pytest.approx(3.4615, rel=RTOL)


def test_method1_small_temperature_range():
    # chs = 0.00185*4**2 - 0.0433*4 + 0.4023 = 0.2587
    # 0.2587 * 0.0135 * 13.1333 * 37.8 * sqrt(4) = 3.4676
    result = run(20, 22, 18, method=1)
    assert result.iloc[0] == pytest.approx(3.4676, rel=RTOL)


def test_default_method_is_method0():
    default = run(20, 26, 14, k=0.0023)
    explicit = run(20, 26, 14, k=0.0023, method=0)
    np.testing.assert_allclose(default.values, explicit.values)


@pytest.mark.parametrize("method", [0, 1])
def test_result_is_proportional_to_k(method):
    single = run(20, 26, 14, k=0.0023, method=method)
    double = run(20, 26, 14, k=0.0046, method=method)
    # PET is linear in k, so doubling k doubles PET
    np.testing.assert_allclose(double.values, 2 * single.values)


def test_temperature_range_enters_as_square_root():
    narrow = run(20, 22, 18, k=0.0023)
    wide = run(20, 28, 12, k=0.0023)
    # sqrt(16) / sqrt(4) = 2
    assert wide.iloc[0] / narrow.iloc[0] == pytest.approx(2.0, rel=1e-6)


def test_negative_values_are_clipped_by_default():
    # (-20 + 17.8) = -2.2 < 0, so the unclipped value is negative
    result = run(-20, -14, -26, k=0.0023)
    assert result.iloc[0] == 0


def test_negative_values_are_kept_without_clipping():
    # 0.0023 * 13.1333 * (-2.2) * sqrt(12) = -0.2302 with lambda = 2.45
    # (-0.2213 with lambda = 2.548 at -20 degC; the tolerance covers both)
    result = run(-20, -14, -26, k=0.0023, clip_zero=False)
    assert result.iloc[0] == pytest.approx(-0.2302, rel=0.05)


def test_series_index_is_preserved_and_days_are_independent():
    tmean = series([20, 20, 20])
    tmax = series([26, 22, 28])
    tmin = series([14, 18, 12])
    result = hargreaves(tmean, tmax, tmin, LAT, k=0.0023)
    assert isinstance(result, pd.Series)
    assert result.index.equals(tmean.index)
    # first day is the hand-computed case above: 3.9554
    assert result.iloc[0] == pytest.approx(3.9554, rel=RTOL)
    # Ra changes by less than 1 % over two days, so the ratios follow sqrt(TD)
    # sqrt(4/12) = 0.5774, sqrt(16/12) = 1.1547
    assert result.iloc[1] / result.iloc[0] == pytest.approx(0.5774, rel=0.01)
    assert result.iloc[2] / result.iloc[0] == pytest.approx(1.1547, rel=0.01)


# LOOKS WRONG: default k=0.0135 is stated for method 0, whose equation has no chs or radiation coefficient; I would expect 0.0023 (about 0.0135*0.17), because as documented the default gives about 23.2 mm d-1 for the 20/26/14 degC case, about 5.9 times too high.
# NOT SETTLED: the value of lambda is not stated; should it be a constant 2.45 MJ kg-1 or depend on temperature, such as 2.501 - 0.002361*tmean?
