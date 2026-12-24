import numpy as np
import pandas as pd
import pytest

from pyet.combination import thom_oliver

# Shared definitions (FAO-56), at tmean = 20 degC and pressure = 101.3 kPa:
#   es    = 0.6108*exp(17.27*20/257.3)        = 2.338283 kPa
#   delta = 4098*2.338283/257.3**2            = 0.144740 kPa/degC
#   gamma = 0.000665*101.3                    = 0.067365 kPa/degC
#   lambda = 2.45 MJ/kg
#   ra    = 208/wind (ra_method=1)
# rel=3e-3 allows for a constant or temperature-dependent lambda.
ES = 2.338283
REL = 3e-3


def series(values):
    index = pd.date_range("2020-06-01", periods=len(values), freq="D")
    return pd.Series(values, index=index, dtype=float)


def run(**overrides):
    kwargs = dict(
        tmean=series([20.0]),
        wind=series([2.0]),
        rn=series([10.0]),
        ea=series([ES - 1.0]),
        pressure=101.3,
        r_s=70,
        ra_method=1,
        aw=2.6,
        bw=0.53,
        co2=300,
    )
    kwargs.update(overrides)
    return thom_oliver(**kwargs)


def value(result):
    return float(np.asarray(result)[0])


def test_reference_case():
    # w = 2.6*(1+0.53*2) = 5.356; ra = 104
    # num = 0.144740*10 + 2.5*0.067365*1.0*5.356 = 2.349411
    # den = 2.45*(0.144740 + 0.067365*(1+70/104)) = 0.630743
    # PET = 3.72483
    assert value(run()) == pytest.approx(3.72483, rel=REL)


def test_soil_heat_flux_is_subtracted():
    # num = 0.144740*(10-2) + 0.902011 = 2.059931; PET = 2.059931/0.630743 = 3.26588
    assert value(run(g=series([2.0]))) == pytest.approx(3.26588, rel=REL)


def test_higher_wind_changes_wind_function_and_ra():
    # w = 2.6*(1+0.53*4) = 8.112; ra = 52
    # num = 1.447400 + 2.5*0.067365*8.112 = 2.813552
    # den = 2.45*(0.144740 + 0.067365*(1+70/52)) = 0.741828
    # PET = 3.79273
    assert value(run(wind=series([4.0]))) == pytest.approx(3.79273, rel=REL)


def test_zero_surface_resistance():
    # den = 2.45*(0.144740 + 0.067365) = 0.519656; PET = 2.349411/0.519656 = 4.52109
    assert value(run(r_s=0)) == pytest.approx(4.52109, rel=REL)


def test_no_vapour_pressure_deficit_leaves_radiation_term():
    # num = 0.144740*10 = 1.447400; PET = 1.447400/0.630743 = 2.29475
    assert value(run(ea=series([ES]))) == pytest.approx(2.29475, rel=REL)


def test_custom_wind_coefficients():
    # w = 1*(1+0*2) = 1; num = 1.447400 + 2.5*0.067365 = 1.615811
    # PET = 1.615811/0.630743 = 2.56176
    assert value(run(aw=1.0, bw=0.0)) == pytest.approx(2.56176, rel=REL)


def test_actual_vapour_pressure_from_mean_relative_humidity():
    # ea = 0.5*es, deficit = 1.169142
    # num = 1.447400 + 0.902011*1.169142 = 2.501979
    # PET = 2.501979/0.630743 = 3.96672
    result = run(ea=None, rh=series([50.0]))
    assert value(result) == pytest.approx(3.96672, rel=REL)


def test_pressure_from_elevation():
    # P = 101.3*((293-0.0065*1000)/293)**5.26 = 90.02 kPa
    # gamma = 0.000665*90.02 = 0.059863
    # num = 1.447400 + 2.5*0.059863*5.356 = 2.249
    #     (2.5*0.059863*5.356 = 0.801566, num = 2.248966)
    # den = 2.45*(0.144740 + 0.059863*1.673077) = 0.599992
    # PET = 2.248966/0.599992 = 3.74833
    result = run(pressure=None, elevation=1000)
    assert value(result) == pytest.approx(3.74833, rel=REL)


def test_negative_values_clipped_to_zero():
    # unclipped: 0.144740*(-5)/0.630743 = -1.14737
    result = run(rn=series([-5.0]), ea=series([ES]))
    assert value(result) == pytest.approx(0.0, abs=1e-12)


def test_negative_values_kept_without_clipping():
    # 0.144740*(-5)/0.630743 = -1.14737
    result = run(rn=series([-5.0]), ea=series([ES]), clip_zero=False)
    assert value(result) == pytest.approx(-1.14737, rel=REL)


def test_multiple_days_keep_index_and_order():
    # day 1: reference case = 3.72483
    # day 2: rn=8 gives the same numerator as rn=10, g=2 = 3.26588
    rn = series([10.0, 8.0])
    result = run(
        tmean=series([20.0, 20.0]),
        wind=series([2.0, 2.0]),
        rn=rn,
        ea=series([ES - 1.0, ES - 1.0]),
    )
    assert result.index.equals(rn.index)
    np.testing.assert_allclose(np.asarray(result), [3.72483, 3.26588], rtol=REL)


# LOOKS WRONG: the equation divides 2.5*gamma*(es-ea)*w by lambda, but I would expect lambda to divide only the radiation term, because w = 2.6(1+0.536u2) times a deficit in kPa is Penman's aerodynamic term already in mm/d.
# LOOKS WRONG: the Notes give w = 2.6(1+0.53u2), but the signature default is bw=0.536, so the two statements contradict each other on the default wind coefficient.
# LOOKS WRONG: the default is ra_method=0, but only methods 1 and 2 are documented, so the default aerodynamic resistance is undefined.
# NOT SETTLED: es with tmax and tmin supplied could be e0(tmean) or the mean of e0(tmax) and e0(tmin); which is intended?
# NOT SETTLED: it is unstated whether the srs CO2 correction also applies to a user-supplied r_s or only to r_l; which is intended when co2 differs from 300 ppm?
