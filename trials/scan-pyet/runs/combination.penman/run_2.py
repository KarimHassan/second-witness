import numpy as np
import pandas as pd
import pytest

from pyet.combination import penman

# Shared definitions (FAO-56; Valiantzas 2006, Penman equation):
#   E = D/(D+y) * (Rn-G)/lam + y/(D+y) * 6.43*(aw+bw*u)*(es-ea)/lam
# At tmean = 20 degC and pressure = 101.3 kPa:
#   es    = 0.6108*exp(17.27*20/257.3)     = 2.338285 kPa
#   Delta = 4098*2.338285/257.3**2         = 0.144740 kPa/degC
#   gamma = 0.000665*101.3                 = 0.067365 kPa/degC
#   lam   = 2.501-0.002361*20              = 2.45378 MJ/kg
#   Delta/(Delta+gamma) = 0.682398
#   gamma/(Delta+gamma) = 0.317602
# rel=5e-3 allows for lam = 2.45 and similar rounding of constants.

ES20 = 2.338285
REL = 5e-3


def series(value, periods=3):
    index = pd.date_range("2020-06-01", periods=periods, freq="D")
    return pd.Series(value, index=index, dtype=float)


def check(result, expected):
    np.testing.assert_allclose(
        np.asarray(result, dtype=float), expected, rtol=REL, atol=1e-8
    )


def test_radiation_term_only():
    # es-ea = 0, so E = 0.682398*10/2.45378 = 2.78101
    result = penman(series(20), series(2), rn=series(10), ea=series(ES20),
                    pressure=101.3)
    check(result, 2.78101)


def test_aerodynamic_term_only():
    # rn = 0, es-ea = 1.0, u = 2
    # E = 0.317602*6.43*(1+0.537*2)*1.0/2.45378 = 1.72611
    result = penman(series(20), series(2), rn=series(0),
                    ea=series(ES20 - 1.0), pressure=101.3)
    check(result, 1.72611)


def test_radiation_and_aerodynamic_terms_add():
    # 2.78101 + 1.72611 = 4.50712
    result = penman(series(20), series(2), rn=series(10),
                    ea=series(ES20 - 1.0), pressure=101.3)
    check(result, 4.50712)


def test_soil_heat_flux_is_subtracted_from_net_radiation():
    # Rn-G = 12-2 = 10, so E = 4.50712
    result = penman(series(20), series(2), rn=series(12), g=series(2),
                    ea=series(ES20 - 1.0), pressure=101.3)
    check(result, 4.50712)


def test_calm_conditions_keep_aw_part_of_wind_function():
    # u = 0: E = 0.317602*6.43*1.0*1.0/2.45378 = 0.83226
    result = penman(series(20), series(0.0), rn=series(0),
                    ea=series(ES20 - 1.0), pressure=101.3)
    check(result, 0.83226)


def test_custom_wind_coefficients():
    # aw = 2, bw = 0: E = 0.317602*6.43*2*1.0/2.45378 = 1.66452
    result = penman(series(20), series(3), rn=series(0),
                    ea=series(ES20 - 1.0), pressure=101.3, aw=2, bw=0)
    check(result, 1.66452)


def test_mean_relative_humidity_gives_vapour_pressure_deficit():
    # es-ea = 2.338285*(1-0.5) = 1.169143
    # aerodynamic = 1.72611*1.169143 = 2.01807
    # E = 2.78101 + 2.01807 = 4.79908
    result = penman(series(20), series(2), rn=series(10), rh=series(50),
                    pressure=101.3)
    check(result, 4.79908)


def test_pressure_derived_from_elevation():
    # P = 101.3*((293-0.0065*1000)/293)**5.26 = 90.0247 kPa
    # gamma = 0.000665*90.0247 = 0.059866
    # Delta/(Delta+gamma) = 0.144740/0.204606 = 0.707408
    # E = 0.707408*10/2.45378 = 2.88293
    result = penman(series(20), series(2), rn=series(10), ea=series(ES20),
                    elevation=1000)
    check(result, 2.88293)


def test_net_radiation_computed_from_solar_radiation():
    # tmax = tmin = tmean = 20, ea = 1.338285, rs = 15, rso = 20
    # Rns = (1-0.23)*15 = 11.55
    # sigma*T**4 = 4.903e-9*293.16**4 = 36.21435
    # humidity factor = 0.34-0.14*sqrt(1.338285) = 0.178042
    # cloud factor = 1.35*15/20-0.35 = 0.6625
    # Rnl = 36.21435*0.178042*0.6625 = 4.27159
    # Rn = 11.55-4.27159 = 7.27841
    # E = 0.682398*7.27841/2.45378 + 1.72611 = 3.75024
    result = penman(series(20), series(2), rs=series(15), rso=series(20),
                    tmax=series(20), tmin=series(20),
                    ea=series(ES20 - 1.0), pressure=101.3)
    check(result, 3.75024)


def test_negative_values_clipped_by_default():
    # E = 0.682398*(-5)/2.45378 = -1.39050, clipped to 0
    result = penman(series(20), series(2), rn=series(-5), ea=series(ES20),
                    pressure=101.3)
    check(result, 0.0)


def test_negative_values_kept_when_clip_zero_false():
    # E = 0.682398*(-5)/2.45378 = -1.39050
    result = penman(series(20), series(2), rn=series(-5), ea=series(ES20),
                    pressure=101.3, clip_zero=False)
    check(result, -1.39050)


def test_series_evaluated_elementwise_and_index_preserved():
    # Rn = 0, 10, 20 with es-ea = 0:
    # E = 0, 2.78101, 5.56202
    rn = series(0)
    rn[:] = [0.0, 10.0, 20.0]
    result = penman(series(20), series(2), rn=rn, ea=series(ES20),
                    pressure=101.3)
    assert isinstance(result, pd.Series)
    assert result.index.equals(rn.index)
    assert result.to_numpy() == pytest.approx([0.0, 2.78101, 5.56202],
                                              rel=REL)


# LOOKS WRONG: the Notes equation multiplies gamma directly by (aw + bw u2)(es - ea), I would expect gamma * 6.43 (aw + bw u2)(es - ea) / lambda, because Valiantzas (2006) needs that factor to give mm d-1 (the tests use it).
# LOOKS WRONG: kab is given the unit [degrees], I would expect a dimensionless [-] coefficient, because it is described as derived from as1 and bs1 to estimate clear-sky radiation.
# NOT SETTLED: with tmax and tmin supplied, should es be e0(tmean) or the average of e0(tmax) and e0(tmin)?
