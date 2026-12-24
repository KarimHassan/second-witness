import numpy as np
import pandas as pd
import pytest

from pyet.combination import priestley_taylor

# Most tests use tmean = 21.6 °C, where 2.501 - 0.002361*21.6 = 2.45 MJ/kg.
# The temperature-dependent and constant latent heat therefore agree.
#
# FAO-56 definitions at T = 21.6 °C and P = 101.3 kPa:
# es     = 0.6108*exp(17.27*21.6/258.9) = 2.580152 kPa
# Delta  = 4098*2.580152/258.9**2       = 0.157744 kPa/°C
# gamma  = 0.000665*101.3               = 0.067365 kPa/°C
# Delta/(Delta+gamma)                   = 0.700746
# alpha*Delta/(Delta+gamma)             = 1.26*0.700746 = 0.882940


def series(*values):
    index = pd.date_range("2001-06-01", periods=len(values), freq="D")
    return pd.Series(values, index=index, dtype=float)


def check(result, expected, rel=1e-3):
    np.testing.assert_allclose(np.asarray(result, dtype=float), expected, rtol=rel)


def test_net_radiation_without_soil_heat_flux():
    result = priestley_taylor(series(21.6), rn=series(15.0), pressure=101.3)
    # 0.882940*15/2.45 = 5.40576
    check(result, [5.40576])


def test_soil_heat_flux_is_subtracted():
    result = priestley_taylor(series(21.6), rn=series(15.0), g=2.0, pressure=101.3)
    # 0.882940*(15-2)/2.45 = 4.68499
    check(result, [4.68499])


def test_negative_soil_heat_flux_adds_energy():
    result = priestley_taylor(series(21.6), rn=series(15.0), g=-2.0, pressure=101.3)
    # 0.882940*(15+2)/2.45 = 6.12652
    check(result, [6.12652])


def test_custom_alpha():
    result = priestley_taylor(
        series(21.6), rn=series(15.0), pressure=101.3, alpha=1.0
    )
    # 5.40576/1.26 = 4.29029
    check(result, [4.29029])


def test_pressure_derived_from_elevation():
    result = priestley_taylor(series(21.6), rn=series(15.0), elevation=1000.0)
    # P = 101.3*((293-6.5)/293)**5.26 = 90.0246 kPa
    # gamma = 0.000665*90.0246 = 0.059866
    # Delta/(Delta+gamma) = 0.157744/0.217610 = 0.724892
    # 1.26*0.724892*15/2.45 = 5.59201
    check(result, [5.59201])


def test_temperature_dependence_at_cool_temperature():
    result = priestley_taylor(series(5.0), rn=series(15.0), pressure=101.3)
    # Delta = 4098*0.872311/242.3**2 = 0.060889
    # Delta/(Delta+gamma) = 0.060889/0.128254 = 0.474756
    # energy term = 1.26*0.474756*15 = 8.97289
    # lambda = 2.45:                  8.97289/2.45     = 3.66240
    # lambda = 2.501-0.002361*5:      8.97289/2.489195 = 3.60474
    value = float(np.asarray(result)[0])
    assert value == pytest.approx(3.66240, rel=1e-3) or value == pytest.approx(
        3.60474, rel=1e-3
    )


def test_multiple_days_keep_index_and_order():
    rn = series(5.0, 10.0, 15.0)
    result = priestley_taylor(series(21.6, 21.6, 21.6), rn=rn, pressure=101.3)
    # 5.40576*(5/15, 10/15, 15/15) = 1.80192, 3.60384, 5.40576
    check(result, [1.80192, 3.60384, 5.40576])
    assert result.index.equals(rn.index)


def test_negative_values_clipped_by_default():
    result = priestley_taylor(
        series(21.6, 21.6), rn=series(-2.0, 15.0), pressure=101.3
    )
    # day 1: 0.882940*(-2)/2.45 = -0.72077 -> 0
    check(result, [0.0, 5.40576])


def test_negative_values_kept_when_clipping_disabled():
    result = priestley_taylor(
        series(21.6), rn=series(-2.0), pressure=101.3, clip_zero=False
    )
    # 0.882940*(-2)/2.45 = -0.72077
    check(result, [-0.72077])


def radiation_result(**kwargs):
    return priestley_taylor(
        series(21.6),
        rs=series(20.0),
        rso=series(25.0),
        tmax=series(26.6),
        tmin=series(16.6),
        rhmax=series(80.0),
        rhmin=series(50.0),
        pressure=101.3,
        **kwargs,
    )


def test_net_radiation_derived_from_solar_radiation():
    # e0(26.6) = 3.482523, e0(16.6) = 1.889153
    # ea = (1.889153*80 + 3.482523*50)/200 = 1.626292
    # humidity term = 0.34 - 0.14*sqrt(1.626292) = 0.161463
    # sigma*(299.76**4 + 289.76**4)/2 = 4.903e-9*7.561768e9 = 37.07535
    # cloud term = 1.35*20/25 - 0.35 = 0.73
    # Rnl = 37.07535*0.161463*0.73 = 4.3700
    # Rn = (1-0.23)*20 - 4.3700 = 11.0300
    # PET = 0.882940*11.0300/2.45 = 3.97503
    check(radiation_result(), [3.97503], rel=2e-3)


def test_custom_albedo():
    # Rn = (1-0.10)*20 - 4.3700 = 13.6300
    # PET = 0.882940*13.6300/2.45 = 4.91203
    check(radiation_result(albedo=0.10), [4.91203], rel=2e-3)


def test_custom_longwave_coefficients():
    # cloud term = 1.0*0.8 + 0.0 = 0.8
    # Rnl = 37.07535*0.161463*0.8 = 4.7890
    # Rn = 15.4 - 4.7890 = 10.6110
    # PET = 0.882940*10.6110/2.45 = 3.82403
    check(radiation_result(a=1.0, b=0.0), [3.82403], rel=2e-3)


# LOOKS WRONG: the example `priestley_taylor(tmean, rn=rn, rh=rh)` passes neither pressure nor elevation, but I would expect one of them to be required, because gamma in the stated equation depends on atmospheric pressure.
# LOOKS WRONG: `kab` is documented as a coefficient derived from as1 and bs1 with unit [degrees], but I would expect it to be dimensionless [-], because as1 and bs1 are dimensionless radiation fractions.

# NOT SETTLED: latent heat of vaporization: should lambda be the FAO-56 constant 2.45 MJ/kg or vary with temperature (2.501 - 0.002361*tmean)?
