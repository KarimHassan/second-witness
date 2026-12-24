import numpy as np
import pandas as pd
import pytest

from pyet.radiation import fao_24

# Expected values follow the equation AS DOCUMENTED, including the terms
# questioned in the notes at the end of this file.
#
# Delta, gamma and pressure use the FAO-56 definitions.
# T = 21.65 degC is chosen so that lambda = 2.45 and
# lambda = 2.501 - 0.002361*T give the same value (2.4499).
#
# es    = 0.6108*exp(17.27*21.65/(21.65+237.3)) = 2.58805 kPa
# Delta = 4098*2.58805/258.95**2 = 0.158166 kPa/degC
# gamma = 0.000665*101.3 = 0.067365 kPa/degC
# lambda*(Delta+gamma) = 2.45*0.225531 = 0.552550
T = 21.65
REL = 2e-3


def series(*values):
    index = pd.date_range("2020-06-01", periods=len(values), freq="D")
    return pd.Series(values, index=index, dtype=float)


def run(rs=20.0, rh=50.0, wind=2.0, **kwargs):
    kwargs.setdefault("pressure", series(101.3))
    return fao_24(series(T), series(wind), series(rs), series(rh), **kwargs)


def test_documented_equation_typical_day():
    # w = 1.066 - 0.065 + 0.09 - 0.02 - 0.7875 - 0.0022 = 0.2813
    # PE = (-0.3*0.158166 + 20*0.77*0.2813)/0.552550 = 7.7542
    result = run()
    assert result.iloc[0] == pytest.approx(7.7542, rel=REL)


def test_documented_equation_second_day():
    # w = 1.066 - 0.039 + 0.045 - 0.006 - 0.2835 - 0.0011 = 0.7814
    # PE = (-0.047450 + 25*0.77*0.7814)/0.552550 = 27.137
    result = run(rs=25.0, rh=30.0, wind=1.0)
    assert result.iloc[0] == pytest.approx(27.137, rel=REL)


def test_dry_calm_day_uses_intercept_of_w():
    # w = 1.066
    # PE = (-0.047450 + 20*0.77*1.066)/0.552550 = 29.624
    result = run(rh=0.0, wind=0.0)
    assert result.iloc[0] == pytest.approx(29.624, rel=REL)


def test_albedo_argument():
    # albedo = 0: PE = (-0.047450 + 20*1.0*0.2813)/0.552550 = 10.096
    result = run(albedo=0.0)
    assert result.iloc[0] == pytest.approx(10.096, rel=REL)


def test_default_albedo_is_023():
    np.testing.assert_allclose(run().values, run(albedo=0.23).values)


def test_negative_values_clipped_by_default():
    # rs = 0: PE = -0.047450/0.552550 = -0.08587, clipped to 0
    result = run(rs=0.0)
    assert result.iloc[0] == 0.0


def test_negative_values_kept_without_clipping():
    # PE = -0.3*0.158166/0.552550 = -0.08587
    result = run(rs=0.0, clip_zero=False)
    assert result.iloc[0] == pytest.approx(-0.08587, rel=REL)


def test_pressure_from_elevation():
    # P = 101.3*((293 - 0.0065*1000)/293)**5.26 = 90.025 kPa
    # gamma = 0.000665*90.025 = 0.059867
    # PE = 4.28457/(2.45*(0.158166 + 0.059867)) = 8.021
    result = run(pressure=None, elevation=1000.0)
    assert result.iloc[0] == pytest.approx(8.021, rel=REL)


def test_series_is_computed_elementwise_and_keeps_index():
    tmean = series(T, T)
    result = fao_24(
        tmean,
        series(2.0, 1.0),
        series(20.0, 25.0),
        series(50.0, 30.0),
        pressure=series(101.3, 101.3),
    )
    assert isinstance(result, pd.Series)
    assert result.index.equals(tmean.index)
    # Same hand calculations as the two single-day tests above
    np.testing.assert_allclose(result.values, [7.7542, 27.137], rtol=REL)


# LOOKS WRONG: w has -3.15*(rh/100)^2, I would expect -0.315*(rh/100)^2, because Jensen et al. (1990) give -0.315e-4*RH^2 with RH in percent.
# LOOKS WRONG: w ends in -0.0011*u_2, I would expect -0.0011*u_2^2, because the cited polynomial has a quadratic wind term.
# LOOKS WRONG: PE = (-0.3*Delta + Rs*(1-albedo)*w)/(lambda*(Delta+gamma)), I would expect -0.3 + w*Delta/(Delta+gamma)*Rs/lambda, because Delta weights the radiation term and the -0.3 mm/d intercept stands alone.
# LOOKS WRONG: Rs is multiplied by (1-albedo), I would expect incoming Rs without it, because the FAO-24 radiation method is calibrated on solar radiation rather than net shortwave radiation.

# NOT SETTLED: lambda, gamma and Delta are not defined in the documentation; should lambda be fixed at 2.45 MJ/kg or vary with temperature, and which formulas give gamma and Delta?
# NOT SETTLED: pressure and elevation are both optional; which one takes precedence when both are given?
