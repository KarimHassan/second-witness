import numpy as np
import pandas as pd
import pytest

from pyet.temperature import linacre

# Equation (Linacre 1977; Xu & Singh 2001, eq. 5):
#   PET = (500 * Tm / (100 - lat) + 15 * (Ta - Td)) / (80 - Ta)
#   Tm = Ta + 0.006 * elevation


def _series(values):
    index = pd.date_range("2001-06-01", periods=len(values), freq="D")
    return pd.Series(values, index=index, dtype=float)


@pytest.mark.parametrize(
    "tmean, elevation, lat, tdew, expected",
    [
        # Tm=20.6; 500*20.6/50=206; 15*10=150; 356/60
        (20.0, 100.0, 50.0, 10.0, 356.0 / 60.0),
        # Tm=25; 500*25/100=125; 15*10=150; 275/55=5
        (25.0, 0.0, 0.0, 15.0, 5.0),
        # Tm=10+6=16; 500*16/40=200; 15*5=75; 275/70
        (10.0, 1000.0, 60.0, 5.0, 275.0 / 70.0),
        # Tm=30+3=33; 500*33/80=206.25; 15*12=180; 386.25/50=7.725
        (30.0, 500.0, 20.0, 18.0, 7.725),
    ],
)
def test_linacre_matches_equation(tmean, elevation, lat, tdew, expected):
    result = linacre(_series([tmean]), elevation, lat, tdew=_series([tdew]))
    np.testing.assert_allclose(np.asarray(result), [expected], rtol=1e-6)


def test_linacre_series_is_elementwise_and_keeps_index():
    tmean = _series([20.0, 10.0, 30.0])
    tdew = _series([10.0, 5.0, 18.0])
    result = linacre(tmean, 100.0, 50.0, tdew=tdew)
    # Tm=[20.6, 10.6, 30.6]; 500*Tm/50=[206, 106, 306]
    # 15*(Ta-Td)=[150, 75, 180]; numerators=[356, 181, 486]
    # denominators 80-Ta=[60, 70, 50]
    expected = [356.0 / 60.0, 181.0 / 70.0, 486.0 / 50.0]
    assert isinstance(result, pd.Series)
    pd.testing.assert_index_equal(result.index, tmean.index)
    np.testing.assert_allclose(result.to_numpy(), expected, rtol=1e-6)


def test_linacre_clips_negative_values_by_default():
    # Tm=-20; 500*(-20)/50=-200; 15*2=30; -170/100=-1.7, clipped to 0
    result = linacre(_series([-20.0]), 0.0, 50.0, tdew=_series([-22.0]))
    np.testing.assert_allclose(np.asarray(result), [0.0], atol=1e-12)


def test_linacre_keeps_negative_values_when_clip_zero_false():
    # Tm=-20; 500*(-20)/50=-200; 15*2=30; -170/100=-1.7
    result = linacre(
        _series([-20.0]), 0.0, 50.0, tdew=_series([-22.0]), clip_zero=False
    )
    np.testing.assert_allclose(np.asarray(result), [-1.7], rtol=1e-6)


# LOOKS WRONG: the equation defines no T_m and never uses elevation, I would expect "T_m = T_a + 0.006 h" to be stated, because elevation is a required argument and Linacre's method depends on it.
# LOOKS WRONG: lat is documented as "optional", I would expect it to be required, because the signature gives it no default and the equation needs it.

# NOT SETTLED: the example omits tdew, tmax and tmin, so how is T_d obtained when tdew is not given, and which inputs are then required or take precedence?
# NOT SETTLED: the sign of lat for southern-hemisphere sites is not stated, so should a negative latitude enter (100 - lat) as given or as its absolute value?
