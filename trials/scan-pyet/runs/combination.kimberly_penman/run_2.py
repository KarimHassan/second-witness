import numpy as np
import pandas as pd
import pytest

from pyet.combination import kimberly_penman

# Shared definitions (FAO-56), for tmean = 20 degC and pressure = 101.3 kPa.
# es    = 0.6108 * exp(17.27*20 / (20+237.3))            = 2.338281 kPa
ES = 0.6108 * np.exp(17.27 * 20.0 / 257.3)
# Delta = 4098 * 2.338281 / 257.3**2                     = 0.144740 kPa/degC
DELTA = 4098.0 * ES / 257.3**2
# gamma = 0.000665 * 101.3                               = 0.067365 kPa/degC
GAMMA = 0.000665 * 101.3
# lambda = 2.501 - 0.002361*20                           = 2.453780 MJ/kg
LAM = 2.501 - 0.002361 * 20.0

# rel=5e-3 covers the small differences between standard forms of gamma and lambda
REL = 5e-3


def run(date="2021-06-22", wind=2.0, rn=10.0, deficit=1.0, **kwargs):
    index = pd.DatetimeIndex([date])
    return kimberly_penman(
        tmean=pd.Series([20.0], index=index),
        wind=pd.Series([wind], index=index),
        rn=pd.Series([rn], index=index),
        ea=pd.Series([ES - deficit], index=index),
        pressure=101.3,
        **kwargs,
    )


def test_radiation_term_only_when_air_is_saturated():
    # es - ea = 0, so PET = 0.144740*10 / (2.453780*(0.144740+0.067365))
    #                     = 1.447400 / 0.520458 = 2.7810 mm/d
    result = run(deficit=0.0)
    assert result.iloc[0] == pytest.approx(2.7810, rel=REL)


def test_soil_heat_flux_is_subtracted_from_net_radiation():
    # Rn - G = 12 - 2 = 10, so PET = 1.447400 / 0.520458 = 2.7810 mm/d
    result = run(rn=12.0, g=2.0, deficit=0.0)
    assert result.iloc[0] == pytest.approx(2.7810, rel=REL)


def test_documented_wind_function_on_day_173():
    # w = 2*(0.4 + 0.14*exp(0)) + (0.605 + 0.345*exp(-(-70/80)**2))
    #   = 1.080000 + 0.765440 = 1.845440
    # PET = (1.447400 + 0.067365*1.0*1.845440) / 0.520458
    #     = (1.447400 + 0.124317) / 0.520458 = 3.0199 mm/d
    result = run(date="2021-06-22")
    assert result.iloc[0] == pytest.approx(3.0199, rel=REL)


def test_documented_wind_function_on_day_243():
    # w = 2*(0.4 + 0.14*exp(-(70/58)**2)) + (0.605 + 0.345*exp(0))
    #   = 0.865248 + 0.950000 = 1.815248
    # PET = (1.447400 + 0.067365*1.815248) / 0.520458
    #     = (1.447400 + 0.122283) / 0.520458 = 3.0160 mm/d
    result = run(date="2021-08-31")
    assert result.iloc[0] == pytest.approx(3.0160, rel=REL)


def test_documented_wind_function_in_calm_air():
    # u2 = 0, so w = 0.605 + 0.345*exp(-(-70/80)**2) = 0.765440
    # PET = (1.447400 + 0.067365*0.765440) / 0.520458
    #     = (1.447400 + 0.051564) / 0.520458 = 2.8801 mm/d
    result = run(wind=0.0)
    assert result.iloc[0] == pytest.approx(2.8801, rel=REL)


def test_negative_values_are_clipped_by_default():
    # PET = 0.144740*(-5) / 0.520458 = -1.3905, clipped to 0
    result = run(rn=-5.0, deficit=0.0)
    assert result.iloc[0] == 0.0


def test_negative_values_are_kept_without_clipping():
    # PET = 0.144740*(-5) / 0.520458 = -1.3905 mm/d
    result = run(rn=-5.0, deficit=0.0, clip_zero=False)
    assert result.iloc[0] == pytest.approx(-1.3905, rel=REL)


def test_series_index_is_preserved():
    result = run()
    assert isinstance(result, pd.Series)
    assert result.index.equals(pd.DatetimeIndex(["2021-06-22"]))


# LOOKS WRONG: the aerodynamic term is stated as gamma*(es-ea)*w with no conversion constant; I would expect 6.43*gamma*(es-ea)*w (MJ m-2 d-1 kPa-1), because without it the energy units do not match and the term is far too small.
# LOOKS WRONG: u2 multiplies the day-173 bracket; Wright (1982) has Wf = aw + bw*u2, where u2 multiplies bw = 0.605 + 0.345*exp(-((J-243)/80)^2) and aw stands alone.
# LOOKS WRONG: the day-173 amplitude is 0.14; I would expect 1.4, as in aw = 0.4 + 1.4*exp(-((J-173)/58)^2).
# LOOKS WRONG: the Notes say "Following Oudin (2005)" while the summary cites Wright (1982); Wright should be the source of this equation and its wind function.
# LOOKS WRONG: kab is given the unit [degrees]; I would expect a dimensionless coefficient, since it is derived from as1 and bs1 to estimate clear-sky radiation.
# NOT SETTLED: the day-of-year terms are seasonal and no hemisphere is stated; should J be shifted for southern-hemisphere sites?
# NOT SETTLED: when tmax and tmin are supplied, is es the saturation pressure at tmean or the average of those at tmax and tmin?
