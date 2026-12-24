import numpy as np
import pandas as pd
import pytest

from pyet.temperature import romanenko

# Intended equation: PET = k * (1 + Tmean/25)**2 * (1 - ea/es).
# Romanenko's form, E = 0.0018 * (25 + T)**2 * (100 - RH) [mm/month], shows that
# the square applies to the whole (1 + T/25) term.
# With mean relative humidity, ea/es = RH/100.


def _series(values):
    index = pd.date_range("2001-01-01", periods=len(values), freq="D")
    return pd.Series(values, index=index, dtype=float)


@pytest.mark.parametrize(
    "tmean, rh, expected",
    [
        (25.0, 50.0, 9.0),     # 4.5 * (1 + 1)**2 * 0.5 = 4.5 * 4 * 0.5
        (0.0, 0.0, 4.5),       # 4.5 * 1**2 * 1
        (12.5, 60.0, 4.05),    # 4.5 * 1.5**2 * 0.4 = 4.5 * 2.25 * 0.4
        (20.0, 70.0, 4.374),   # 4.5 * 1.8**2 * 0.3 = 4.5 * 3.24 * 0.3
        (30.0, 40.0, 13.068),  # 4.5 * 2.2**2 * 0.6 = 4.5 * 4.84 * 0.6
        (-10.0, 50.0, 0.81),   # 4.5 * 0.6**2 * 0.5 = 4.5 * 0.36 * 0.5
    ],
)
def test_series_default_k(tmean, rh, expected):
    result = romanenko(_series([tmean]), _series([rh]))
    np.testing.assert_allclose(result.to_numpy(), [expected], rtol=1e-3)


def test_multi_day_series_is_elementwise_and_keeps_index():
    tmean = _series([25.0, 0.0, 12.5])
    rh = _series([50.0, 0.0, 60.0])
    result = romanenko(tmean, rh)
    assert isinstance(result, pd.Series)
    assert result.index.equals(tmean.index)
    # 4.5*4*0.5 = 9.0; 4.5*1*1 = 4.5; 4.5*2.25*0.4 = 4.05
    np.testing.assert_allclose(result.to_numpy(), [9.0, 4.5, 4.05], rtol=1e-3)


def test_custom_k():
    result = romanenko(_series([25.0]), _series([50.0]), k=3.0)
    # 3.0 * 4 * 0.5 = 6.0
    np.testing.assert_allclose(result.to_numpy(), [6.0], rtol=1e-3)


def test_saturated_air_gives_zero():
    result = romanenko(_series([5.0, 25.0]), _series([100.0, 100.0]))
    # 1 - 100/100 = 0
    np.testing.assert_allclose(result.to_numpy(), [0.0, 0.0], atol=1e-9)


def test_tmax_tmin_with_mean_rh_keeps_rh_ratio():
    result = romanenko(
        _series([20.0]),
        _series([70.0]),
        tmax=_series([26.0]),
        tmin=_series([14.0]),
    )
    # ea/es = 0.7, so 4.5 * 3.24 * 0.3 = 4.374
    np.testing.assert_allclose(result.to_numpy(), [4.374], rtol=1e-3)


def test_constant_temperature_and_humidity_extremes_match_mean_inputs():
    result = romanenko(
        _series([20.0]),
        _series([70.0]),
        tmax=_series([20.0]),
        tmin=_series([20.0]),
        rhmax=_series([70.0]),
        rhmin=_series([70.0]),
    )
    # No daily variation: ea/es = 0.7, so 4.5 * 3.24 * 0.3 = 4.374
    np.testing.assert_allclose(result.to_numpy(), [4.374], rtol=1e-3)


def test_clip_zero_default_replaces_negative_values():
    result = romanenko(_series([25.0, 25.0]), _series([110.0, 50.0]))
    # 4.5 * 4 * (1 - 1.1) = -1.8, clipped to 0; 4.5 * 4 * 0.5 = 9.0
    np.testing.assert_allclose(result.to_numpy(), [0.0, 9.0], rtol=1e-3, atol=1e-9)


def test_clip_zero_false_keeps_negative_values():
    result = romanenko(_series([25.0]), _series([110.0]), clip_zero=False)
    # 4.5 * 4 * (1 - 1.1) = -1.8
    np.testing.assert_allclose(result.to_numpy(), [-1.8], rtol=1e-3)


# LOOKS WRONG: the equation reads k(1 + (Tmean/25)^2 (1 - ea/es), I would expect k(1 + Tmean/25)^2 (1 - ea/es), because a parenthesis is unmatched and Romanenko uses (25 + T)^2, not 1 + (T/25)^2.
# LOOKS WRONG: the default k=4.5 with output in mm d-1, I would expect about 3.75, because 0.0018 * 25^2 * 100 = 112.5 mm per month, which is 3.75 mm d-1 for a 30-day month.

# NOT SETTLED: how rhmax and rhmin enter ea/es and whether they override rh, so should they be combined with e_s(tmin) and e_s(tmax) as in FAO-56, or averaged, or ignored when rh is given?
