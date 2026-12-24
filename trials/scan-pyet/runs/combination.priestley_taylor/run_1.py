import numpy as np
import pandas as pd
import pytest

from pyet.combination import priestley_taylor

# Most tests use tmean = 21.6 degC, where 2.501 - 0.002361*T = 2.4500 MJ/kg,
# so the FAO-56 constant and temperature-dependent latent heat agree.
#
# es(21.6) = 0.6108*exp(17.27*21.6/258.9) = 2.580151 kPa
# Delta = 4098*2.580151/258.9**2 = 0.157744 kPa/degC
# gamma = 0.000665*101.3 = 0.0673645 kPa/degC
# Delta/(Delta+gamma) = 0.700745


def series(values, start="2015-09-03"):
    values = np.atleast_1d(values).astype(float)
    index = pd.date_range(start, periods=len(values), freq="D")
    return pd.Series(values, index=index)


def check(result, expected, rtol=1e-3):
    assert isinstance(result, pd.Series)
    np.testing.assert_allclose(result.to_numpy(), np.atleast_1d(expected), rtol=rtol)


def test_net_radiation_given():
    result = priestley_taylor(series(21.6), rn=series(15), pressure=101.3)
    # 1.26*0.700745*15/2.45 = 5.40575
    check(result, 5.40575)


def test_soil_heat_flux_is_subtracted():
    result = priestley_taylor(series(21.6), rn=series(15), g=2, pressure=101.3)
    # 1.26*0.700745*(15-2)/2.45 = 4.68498
    check(result, 4.68498)


def test_negative_soil_heat_flux_adds_energy():
    result = priestley_taylor(series(21.6), rn=series(15), g=-2, pressure=101.3)
    # 1.26*0.700745*(15+2)/2.45 = 6.12652
    check(result, 6.12652)


def test_custom_alpha():
    result = priestley_taylor(series(21.6), rn=series(15), pressure=101.3, alpha=1.0)
    # 1.0*0.700745*15/2.45 = 4.29028
    check(result, 4.29028)


def test_series_is_computed_elementwise_and_keeps_index():
    tmean = series([21.6, 21.6, 21.6])
    result = priestley_taylor(tmean, rn=series([5, 10, 15]), pressure=101.3)
    # 1.26*0.700745*[5, 10, 15]/2.45 = [1.80192, 3.60383, 5.40575]
    check(result, [1.80192, 3.60383, 5.40575])
    pd.testing.assert_index_equal(result.index, tmean.index)


@pytest.mark.parametrize(
    "tmean, expected",
    [
        # es = 0.6108*exp(17.27*5/242.3) = 0.87231; Delta = 0.060889
        # 1.26*(0.060889/0.128254)*10/lambda, lambda = 2.45 to 2.48920
        # lies between 2.40300 and 2.44146; midpoint 2.42223
        (5.0, 2.42223),
        # es = 0.6108*exp(17.27*35/272.3) = 5.62284; Delta = 0.310746
        # 1.26*(0.310746/0.378111)*10/lambda, lambda = 2.41837 to 2.45
        # lies between 4.22684 and 4.28212; midpoint 4.25448
        (35.0, 4.25448),
    ],
)
def test_temperature_dependence(tmean, expected):
    result = priestley_taylor(series(tmean), rn=series(10), pressure=101.3)
    # tolerance spans both accepted latent heat conventions
    check(result, expected, rtol=0.0085)


def test_pressure_from_elevation():
    result = priestley_taylor(series(21.6), rn=series(15), elevation=1800)
    # P = 101.3*((293-0.0065*1800)/293)**5.26 = 81.756 kPa
    # gamma = 0.000665*81.756 = 0.054368
    # 1.26*(0.157744/0.212112)*15/2.45 = 5.73697
    check(result, 5.73697)


def test_negative_values_clipped_by_default():
    result = priestley_taylor(series(21.6), rn=series(-3), pressure=101.3)
    # 1.26*0.700745*(-3)/2.45 = -1.08115, clipped to 0
    np.testing.assert_allclose(result.to_numpy(), [0.0], atol=1e-12)


def test_negative_values_kept_without_clipping():
    result = priestley_taylor(
        series(21.6), rn=series(-3), pressure=101.3, clip_zero=False
    )
    # 1.26*0.700745*(-3)/2.45 = -1.08115
    check(result, -1.08115)


def test_net_radiation_from_solar_radiation_with_rhmax_rhmin():
    result = priestley_taylor(
        series(21.6),
        rs=series(18),
        rso=series(24),
        tmax=series(26.6),
        tmin=series(16.6),
        rhmax=series(80),
        rhmin=series(50),
        pressure=101.3,
    )
    # ea = (1.889153*0.80 + 3.482523*0.50)/2 = 1.626292 kPa
    # Rnl = 4.903e-9*(299.76**4 + 289.76**4)/2
    #       *(0.34 - 0.14*sqrt(1.626292))*(1.35*18/24 - 0.35) = 3.96589
    # Rn = (1-0.23)*18 - 3.96589 = 9.89411
    # PET = 1.26*0.700745*9.89411/2.45 = 3.56567
    check(result, 3.56567)


def test_net_radiation_from_solar_radiation_with_mean_rh():
    result = priestley_taylor(
        series(21.6),
        rs=series(18),
        rso=series(24),
        tmax=series(21.6),
        tmin=series(21.6),
        rh=series(60),
        pressure=101.3,
    )
    # ea = 0.60*2.580151 = 1.548091 kPa
    # Rnl = 4.903e-9*294.76**4*(0.34 - 0.14*sqrt(1.548091))*0.6625 = 4.06566
    # Rn = 13.86 - 4.06566 = 9.79434
    # PET = 1.26*0.700745*9.79434/2.45 = 3.52971
    check(result, 3.52971)


def test_clear_sky_radiation_from_elevation_and_latitude():
    result = priestley_taylor(
        series(21.6),
        rs=series(18),
        tmax=series(26.6),
        tmin=series(16.6),
        rhmax=series(80),
        rhmin=series(50),
        elevation=0,
        lat=np.deg2rad(-20),
    )
    # FAO-56 example 8: 3 September at 20 S, Ra = 32.2 MJ/m2/d
    # Rso = (0.25 + 0.5 + 2e-5*0)*32.2 = 24.15
    # Rnl = 3.96589*(1.35*18/24.15 - 0.35)/0.6625 = 3.92824
    # Rn = 13.86 - 3.92824 = 9.93176
    # PET = 1.26*0.700745*9.93176/2.45 = 3.57923
    check(result, 3.57923, rtol=2e-3)


# LOOKS WRONG: the example `priestley_taylor(tmean, rn=rn, rh=rh)` gives neither pressure nor elevation, I would expect one of them, because gamma in the stated equation depends on atmospheric pressure and rh is not needed when rn is given.
# LOOKS WRONG: `kab` is documented in [degrees], I would expect it to be dimensionless [-], because a coefficient derived from as1 and bs1 for clear-sky radiation is not an angle.

# NOT SETTLED: latent heat of vaporization, should lambda be the FAO-56 constant 2.45 MJ/kg or vary with temperature (for example 2.501 - 0.002361*tmean)?
# NOT SETTLED: actual vapour pressure from mean rh, should it be rh times the average of es(tmax) and es(tmin), or rh times es(tmean)?
