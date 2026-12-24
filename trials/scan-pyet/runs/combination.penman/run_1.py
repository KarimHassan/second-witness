import numpy as np
import pandas as pd
import pytest

from pyet.combination import penman

# Equation (Penman 1948, in the form given by Valiantzas 2006):
#   E = D/(D+g) * (Rn-G)/lambda + g/(D+g) * 6.43*(aw+bw*u2)*(es-ea)/lambda
# The factor 6.43/lambda converts the wind function to mm d-1 kPa-1.
#
# Shared values at tmean = 21.6 degC and pressure = 101.3 kPa.
# This temperature makes lambda = 2.501 - 0.002361*21.6 = 2.450 MJ/kg,
# so constant and temperature-dependent lambda agree.
#   es    = 0.6108*exp(17.27*21.6/(21.6+237.3)) = 2.580153 kPa
#   Delta = 4098*2.580153/(258.9**2)            = 0.157744 kPa/degC
#   gamma = 0.000665*101.3                      = 0.067365 kPa/degC
#   Delta/(Delta+gamma) = 0.700747
#   gamma/(Delta+gamma) = 0.299253

TMEAN = 21.6
REL = 2e-3


def series(*values):
    index = pd.date_range("2001-06-01", periods=len(values), freq="D")
    return pd.Series(values, index=index, dtype=float)


def run(**kwargs):
    args = dict(
        tmean=series(TMEAN),
        wind=series(2.0),
        rn=series(12.0),
        ea=series(1.4),
        pressure=101.3,
    )
    args.update(kwargs)
    return penman(**args)


def check(result, *expected):
    np.testing.assert_allclose(np.asarray(result, dtype=float), expected, rel=REL)


def test_base_case():
    # radiation: 0.700747*12/2.45 = 3.432230
    # aero: 0.299253*6.43*(1+0.537*2)*(2.580153-1.4)/2.45 = 1.922341
    # total: 5.354571
    check(run(), 5.354571)


def test_soil_heat_flux_is_subtracted():
    # 0.700747*(12-2)/2.45 + 1.922341 = 2.860192 + 1.922341 = 4.782533
    check(run(g=series(2.0)), 4.782533)


def test_zero_wind_keeps_aw_term():
    # aero: 0.299253*6.43*1*1.180153/2.45 = 0.926877
    # total: 3.432230 + 0.926877 = 4.359107
    check(run(wind=series(0.0)), 4.359107)


def test_custom_wind_coefficients():
    # aero: 0.299253*6.43*(0.5+1*3)*1.180153/2.45 = 3.244068
    # total: 3.432230 + 3.244068 = 6.676298
    check(run(wind=series(3.0), aw=0.5, bw=1.0), 6.676298)


def test_actual_vapour_pressure_from_mean_rh():
    # ea = 0.50*2.580153 = 1.290076, es-ea = 1.290076
    # aero: 1.922341*1.290076/1.180153 = 2.101394
    # total: 3.432230 + 2.101394 = 5.533624
    check(run(ea=None, rh=series(50.0)), 5.533624)


def test_elevation_zero_gives_sea_level_pressure():
    # P = 101.3*((293-0.0065*0)/293)**5.26 = 101.3, same as the base case
    check(run(pressure=None, elevation=0.0), 5.354571)


def test_negative_result_is_clipped_by_default():
    # rh=100 removes the aero term: 0.700747*(-10)/2.45 = -2.860192, clipped to 0
    result = run(rn=series(-10.0), ea=None, rh=series(100.0))
    np.testing.assert_allclose(np.asarray(result, dtype=float), [0.0], atol=1e-10)


def test_negative_result_kept_without_clipping():
    # 0.700747*(-10)/2.45 = -2.860192
    result = run(rn=series(-10.0), ea=None, rh=series(100.0), clip_zero=False)
    check(result, -2.860192)


def test_net_radiation_from_solar_radiation():
    # Rns = (1-0.23)*18 = 13.86
    # sigma*T**4 = 4.903e-9*294.76**4 = 37.01145
    # humidity factor = 0.34-0.14*sqrt(1.4) = 0.174350
    # cloud factor = 1.35*18/24-0.35 = 0.6625
    # Rnl = 37.01145*0.174350*0.6625 = 4.275077
    # Rn = 13.86-4.275077 = 9.584923
    # total: 0.700747*9.584923/2.45 + 1.922341 = 4.663813
    result = run(
        rn=None,
        rs=series(18.0),
        rso=series(24.0),
        tmax=series(TMEAN),
        tmin=series(TMEAN),
    )
    check(result, 4.663813)


def test_series_is_evaluated_day_by_day_and_keeps_index():
    # day 1: base case = 5.354571
    # day 2: 0.700747*8/2.45 + 1.922341 = 2.288153 + 1.922341 = 4.210494
    tmean = series(TMEAN, TMEAN)
    result = run(
        tmean=tmean,
        wind=series(2.0, 2.0),
        rn=series(12.0, 8.0),
        ea=series(1.4, 1.4),
    )
    assert isinstance(result, pd.Series)
    pd.testing.assert_index_equal(result.index, tmean.index)
    check(result, 5.354571, 4.210494)


# LOOKS WRONG: the documented equation has gamma*(aw+bw*u2)*(es-ea) with no conversion factor; I would expect 6.43*(aw+bw*u2)*(es-ea)/lambda (about 2.6 times larger), as in Penman and Valiantzas, and the tests use that form.
# LOOKS WRONG: kab is given in [degrees]; I would expect it to be dimensionless [-], because it is described as a coefficient derived from the radiation fractions as1 and bs1.
# LOOKS WRONG: the default albedo is 0.23, a reference grass value; Penman's open-water wind function (aw=1) would normally go with a water albedo of about 0.05 to 0.08.

# NOT SETTLED: es when tmax and tmin are given; should it be es(tmean) or the mean of es(tmax) and es(tmin)?
# NOT SETTLED: the latent heat of vaporization; should lambda be fixed at 2.45 MJ/kg or vary with tmean?
