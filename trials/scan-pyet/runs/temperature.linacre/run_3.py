import numpy as np
import pandas as pd
import pytest

from pyet.temperature import linacre

# Equation (Linacre 1977; eq. 5 in Xu and Singh 2001):
#   PET = (500 * Tm / (100 - lat) + 15 * (Ta - Td)) / (80 - Ta)
#   Tm = Ta + 0.006 * elevation   (definition from the cited sources)
#   Ta = tmean [°C], Td = tdew [°C], lat [°], elevation [m]


def make_series(values):
    index = pd.date_range("2001-06-01", periods=len(values), freq="D")
    return pd.Series(values, index=index, dtype=float)


@pytest.mark.parametrize(
    "tmean, tdew, elevation, lat, expected",
    [
        # Tm = 20 + 0.6 = 20.6; 500*20.6/50 = 206; 15*10 = 150; 356/60
        (20.0, 10.0, 100.0, 50.0, 356.0 / 60.0),
        # Tm = 25; 500*25/60 = 208.333333; 15*10 = 150; 358.333333/55
        (25.0, 15.0, 0.0, 40.0, (12500.0 / 60.0 + 150.0) / 55.0),
        # Tm = 15 + 3 = 18; 500*18/75 = 120; 15*10 = 150; 270/65
        (15.0, 5.0, 500.0, 25.0, 270.0 / 65.0),
        # Tm = 10 + 6 = 16; 500*16/100 = 80; 15*6 = 90; 170/70
        (10.0, 4.0, 1000.0, 0.0, 170.0 / 70.0),
    ],
)
def test_matches_equation_for_single_day(tmean, tdew, elevation, lat, expected):
    result = linacre(
        make_series([tmean]), elevation, lat, tdew=make_series([tdew])
    )
    assert result.iloc[0] == pytest.approx(expected, rel=1e-6)


def test_series_is_computed_element_wise_and_keeps_index():
    tmean = make_series([20.0, 30.0, 10.0])
    tdew = make_series([10.0, 18.0, 10.0])
    result = linacre(tmean, 100.0, 50.0, tdew=tdew)
    expected = [
        356.0 / 60.0,  # (500*20.6/50 + 15*10) / (80-20)
        486.0 / 50.0,  # (500*30.6/50 + 15*12) / (80-30) = (306+180)/50
        106.0 / 70.0,  # (500*10.6/50 + 0) / (80-10)
    ]
    assert isinstance(result, pd.Series)
    assert result.index.equals(tmean.index)
    np.testing.assert_allclose(result.to_numpy(), expected, rtol=1e-6)


def test_array_inputs():
    result = linacre(
        np.array([20.0, 30.0]), 100.0, 50.0, tdew=np.array([10.0, 18.0])
    )
    # (206 + 150)/60 and (306 + 180)/50
    np.testing.assert_allclose(
        np.asarray(result), [356.0 / 60.0, 486.0 / 50.0], rtol=1e-6
    )


def test_negative_value_is_clipped_by_default():
    # Tm = -10; 500*(-10)/60 = -83.333333; 15*0 = 0; -83.333333/90 < 0
    result = linacre(
        make_series([-10.0]), 0.0, 40.0, tdew=make_series([-10.0])
    )
    assert result.iloc[0] == pytest.approx(0.0, abs=1e-12)


def test_negative_value_is_kept_without_clipping():
    result = linacre(
        make_series([-10.0]),
        0.0,
        40.0,
        tdew=make_series([-10.0]),
        clip_zero=False,
    )
    # (500*(-10)/60) / (80 - (-10)) = -0.925925926
    assert result.iloc[0] == pytest.approx((-5000.0 / 60.0) / 90.0, rel=1e-6)


# LOOKS WRONG: the equation uses signed `lat` in (100 - lat), but I would expect the latitude magnitude |lat|, because otherwise mirrored sites in the two hemispheres get different PET from identical weather.
# LOOKS WRONG: T_m is not defined and `elevation` does not appear in the equation; I would expect T_m = T_a + 0.006 * elevation to be stated, as in Linacre (1977).
# LOOKS WRONG: the example `linacre(tmean, elevation, lat)` passes no tdew, tmax or tmin, but the equation needs T_d; I would expect the example to pass a humidity input or the docstring to say how T_d is estimated.
# LOOKS WRONG: `lat` is documented as "optional", but the signature has no default for it and the equation requires it, so I would expect it to be listed as required.
# NOT SETTLED: the docstring does not say how T_a - T_d is obtained when `tdew` is omitted; which estimate should use `tmax` and `tmin`, and what happens to Linacre's annual temperature range term?
