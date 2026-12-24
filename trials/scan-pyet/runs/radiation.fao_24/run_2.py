import numpy as np
import pandas as pd
import pytest

from pyet.radiation import fao_24

# Expected values use the published FAO-24 radiation method:
#   PE = -0.3 + b * D/(D+g) * Rs*(1-albedo)/lambda
#   b  = 1.066 - 0.13*RH/100 + 0.045*u2 - 0.02*RH/100*u2
#        - 0.315*(RH/100)**2 - 0.0011*u2**2
# This differs from the docstring in the 0.315 coefficient, the squared wind term
# and the placement of -0.3 (see the notes at the end).
# The albedo factor follows the docstring.
#
# Shared FAO-56 terms at T = 20 degC:
#   D = 4098*0.6108*exp(17.27*20/257.3)/257.3**2 = 0.144740 kPa/degC
#   g = 0.000665*101.3 = 0.067365 kPa/degC
#   D/(D+g) = 0.682399
#   lambda = 2.45 MJ/kg
# rel=5e-3 allows for a constant or temperature-dependent lambda.

REL = 5e-3


def series(values):
    index = pd.date_range("2001-06-01", periods=len(values), freq="D")
    return pd.Series(values, index=index, dtype=float)


def run(tmean=20.0, wind=2.0, rs=20.0, rh=50.0, **kwargs):
    if "pressure" in kwargs:
        kwargs["pressure"] = series([kwargs["pressure"]])
    return fao_24(series([tmean]), series([wind]), series([rs]), series([rh]), **kwargs)


def test_reference_case():
    # b = 1.066-0.065+0.09-0.02-0.07875-0.0044 = 0.98785
    # PE = -0.3 + 0.98785*0.682399*(20*0.77/2.45) = 3.937249
    result = run(pressure=101.3)
    assert result.iloc[0] == pytest.approx(3.937249, rel=REL)


def test_humid_windy_case():
    # b = 1.066-0.104+0.225-0.08-0.2016-0.0275 = 0.8779
    # PE = -0.3 + 0.8779*0.682399*(20*0.77/2.45) = 3.465634
    result = run(wind=5.0, rh=80.0, pressure=101.3)
    assert result.iloc[0] == pytest.approx(3.465634, rel=REL)


def test_dry_calm_case():
    # b = 1.066-0.039+0.045-0.006-0.02835-0.0011 = 1.03655
    # PE = -0.3 + 1.03655*0.682399*(25*0.77/2.45) = 5.257677
    result = run(wind=1.0, rs=25.0, rh=30.0, pressure=101.3)
    assert result.iloc[0] == pytest.approx(5.257677, rel=REL)


def test_zero_albedo():
    # PE = -0.3 + 0.98785*0.682399*(20/2.45) = 5.202921
    result = run(pressure=101.3, albedo=0.0)
    assert result.iloc[0] == pytest.approx(5.202921, rel=REL)


def test_pressure_changes_psychrometric_constant():
    # g = 0.000665*80 = 0.0532; D/(D+g) = 0.731232
    # PE = -0.3 + 0.98785*0.731232*(20*0.77/2.45) = 4.240470
    result = run(pressure=80.0)
    assert result.iloc[0] == pytest.approx(4.240470, rel=REL)


def test_elevation_used_to_derive_pressure():
    # P = 101.3*((293-0.0065*1000)/293)**5.26 = 90.0251 kPa
    # g = 0.000665*90.0251 = 0.059867; D/(D+g) = 0.707405
    # PE = -0.3 + 0.98785*0.707405*(20*0.77/2.45) = 4.092520
    result = run(elevation=1000.0)
    assert result.iloc[0] == pytest.approx(4.092520, rel=REL)


def test_negative_value_clipped_by_default():
    # PE = -0.3 + 0.98785*0.682399*(0.5*0.77/2.45) = -0.194069 -> 0
    result = run(rs=0.5, pressure=101.3)
    assert result.iloc[0] == pytest.approx(0.0, abs=1e-12)


def test_negative_value_kept_without_clipping():
    # same arithmetic as above, not clipped: -0.194069
    result = run(rs=0.5, pressure=101.3, clip_zero=False)
    assert result.iloc[0] == pytest.approx(-0.194069, abs=2e-3)


def test_series_is_computed_elementwise_and_keeps_index():
    # values from the reference, humid windy and dry calm cases above
    tmean = series([20.0, 20.0, 20.0])
    wind = series([2.0, 5.0, 1.0])
    rs = series([20.0, 20.0, 25.0])
    rh = series([50.0, 80.0, 30.0])
    pressure = series([101.3, 101.3, 101.3])
    result = fao_24(tmean, wind, rs, rh, pressure=pressure)
    assert isinstance(result, pd.Series)
    assert result.index.equals(tmean.index)
    np.testing.assert_allclose(
        result.to_numpy(), [3.937249, 3.465634, 5.257677], rtol=REL
    )


# LOOKS WRONG: the humidity term is stated as -3.15*(rh/100)^2, I would expect -0.315*(rh/100)^2, because FAO-24 gives -0.315e-4*RH^2 and 3.15 makes the factor negative in very humid air.
# LOOKS WRONG: the last wind term is stated as -0.0011*u_2, I would expect -0.0011*u_2^2, because the published FAO-24 regression is quadratic in wind speed.
# LOOKS WRONG: -0.3 is stated as -0.3*Delta inside the fraction over lambda*(Delta+gamma), I would expect a separate -0.3 mm/d term, because FAO-24 has the form a + b*W*Rs with a = -0.3 mm/d.
# LOOKS WRONG: radiation is stated as Rs*(1-albedo) with albedo 0.23, I would expect incoming Rs without that factor, because the FAO-24 radiation coefficients were fitted to incoming solar radiation.

# NOT SETTLED: "mean day wind speed" could mean the 24-hour mean or the daytime mean (FAO-24 uses daytime wind), so which should the caller supply?
# NOT SETTLED: pressure and elevation are both optional, so which takes precedence when both are given?
