import numpy as np
import pandas as pd
import pytest

from pyet.temperature import linacre

# Documented equation (Linacre 1977; Xu & Singh 2001, eq. 5):
#   PET = (500 * Tm / (100 - lat) + 15 * (Ta - Td)) / (80 - Ta)
# Ta = tmean, Td = tdew, lat in degrees.
# Linacre defines Tm = Ta + 0.006 * h, with h the elevation in metres.


def daily(values):
    return pd.Series(
        values,
        index=pd.date_range("2001-01-01", periods=len(values), freq="D"),
        dtype=float,
    )


@pytest.mark.parametrize(
    "tmean, elevation, lat, tdew, expected",
    [
        # Tm=20; 500*20/50=200; 15*10=150; 350/60
        (20.0, 0.0, 50.0, 10.0, 350 / 60),
        # Tm=20+3=23; 500*23/50=230; 15*10=150; 380/60
        (20.0, 500.0, 50.0, 10.0, 380 / 60),
        # Tm=25+6=31; 500*31/60=15500/60; 15*10=150; /55
        (25.0, 1000.0, 40.0, 15.0, (15500 / 60 + 150) / 55),
        # Equator: Tm=27; 500*27/100=135; 15*7=105; 240/53
        (27.0, 0.0, 0.0, 20.0, 240 / 53),
        # Saturated air: Tm=15; 500*15/50=150; 15*0=0; 150/65
        (15.0, 0.0, 50.0, 15.0, 150 / 65),
    ],
)
def test_matches_documented_equation(tmean, elevation, lat, tdew, expected):
    result = linacre(daily([tmean]), elevation, lat, tdew=daily([tdew]))
    np.testing.assert_allclose(result.to_numpy(), [expected], rtol=1e-10)


def test_series_values_and_index():
    tmean = daily([10.0, 20.0, 30.0])
    tdew = daily([5.0, 10.0, 15.0])
    result = linacre(tmean, 200.0, 45.0, tdew=tdew)
    # Tm = 11.2, 21.2, 31.2; 100-lat = 55
    expected = [
        (5600 / 55 + 75) / 70,  # 500*11.2=5600; 15*5=75; 80-10=70
        (10600 / 55 + 150) / 60,  # 500*21.2=10600; 15*10=150; 80-20=60
        (15600 / 55 + 225) / 50,  # 500*31.2=15600; 15*15=225; 80-30=50
    ]
    assert isinstance(result, pd.Series)
    pd.testing.assert_index_equal(result.index, tmean.index)
    np.testing.assert_allclose(result.to_numpy(), expected, rtol=1e-10)


def test_negative_value_clipped_by_default():
    # Tm=-10; 500*(-10)/50=-100; 15*0=0; -100/90 < 0, so 0
    result = linacre(daily([-10.0]), 0.0, 50.0, tdew=daily([-10.0]))
    np.testing.assert_allclose(result.to_numpy(), [0.0], atol=1e-12)


def test_negative_value_kept_without_clipping():
    # Tm=-10; 500*(-10)/50=-100; 15*0=0; -100/(80+10) = -10/9
    result = linacre(
        daily([-10.0]), 0.0, 50.0, tdew=daily([-10.0]), clip_zero=False
    )
    np.testing.assert_allclose(result.to_numpy(), [-10 / 9], rtol=1e-10)


def test_clipping_leaves_positive_values_unchanged():
    tmean = daily([-10.0, 20.0])
    tdew = daily([-10.0, 10.0])
    result = linacre(tmean, 0.0, 50.0, tdew=tdew, clip_zero=True)
    # day 1: -10/9, clipped to 0; day 2: (200+150)/60
    np.testing.assert_allclose(result.to_numpy(), [0.0, 350 / 60], rtol=1e-10)


# LOOKS WRONG: the equation uses signed `lat` in (100 - lat), but I would expect the absolute latitude, because otherwise mirror-image southern and northern sites with identical weather get different PET.
# LOOKS WRONG: the equation uses Tm without defining it and never uses `elevation`, but I would expect the note to state Tm = tmean + 0.006 * elevation, as in Linacre (1977).
# LOOKS WRONG: `lat` is documented as optional, but I would expect it to be documented as required, because it has no default and the equation needs it.
# NOT SETTLED: `tdew` is optional and `tmax`/`tmin` are accepted, so which formula should estimate dew point when `tdew` is omitted, and which inputs does it require?
