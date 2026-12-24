import numpy as np
import pandas as pd
import pytest

from pyet.combination import penman

# Reference state: tmean = 20 degC, pressure = 101.3 kPa
# es    = 0.6108*exp(17.27*20/(20+237.3)) = 2.338283 kPa           (FAO-56 eq. 11)
# Delta = 4098*2.338283/257.3**2 = 0.144740 kPa/degC               (FAO-56 eq. 13)
# gamma = 0.000665*101.3 = 0.067365 kPa/degC                       (FAO-56 eq. 8)
# Delta/(Delta+gamma) = 0.682398, gamma/(Delta+gamma) = 0.317602
# lambda = 2.45 MJ/kg
#
# Penman as given by Valiantzas (2006):
# E = Delta/(Delta+gamma)*(Rn-G)/lambda
#     + gamma/(Delta+gamma)*6.43*(aw+bw*u2)*(es-ea)/lambda
#
# rel=5e-3 allows for rounding and for a temperature-dependent lambda.
REL = 5e-3


def series(value, periods=3):
    index = pd.date_range("2020-06-01", periods=periods, freq="D")
    return pd.Series(value, index=index, dtype=float)


def check(result, expected):
    assert np.asarray(result, dtype=float) == pytest.approx(
        np.full(len(result), expected), rel=REL
    )


def test_radiation_term_only_when_air_is_saturated():
    result = penman(series(20), series(2), rn=series(10), rh=series(100),
                    pressure=101.3)
    # 0.682398*10/2.45 = 2.785298
    check(result, 2.785298)


def test_soil_heat_flux_is_subtracted_from_net_radiation():
    result = penman(series(20), series(2), rn=series(15), g=series(3),
                    rh=series(100), pressure=101.3)
    # 0.682398*(15-3)/2.45 = 3.342358
    check(result, 3.342358)


def test_combined_radiation_and_aerodynamic_terms():
    result = penman(series(20), series(2), rn=series(10), rh=series(50),
                    pressure=101.3)
    # D = 2.338283*0.5 = 1.169142
    # aero = 0.317602*6.43*(1+0.537*2)*1.169142/2.45 = 2.021174
    # E = 2.785298 + 2.021174 = 4.806472
    check(result, 4.806472)


def test_calm_conditions_keep_aw_part_of_wind_function():
    result = penman(series(20), series(0), rn=series(10), rh=series(50),
                    pressure=101.3)
    # aero = 0.317602*6.43*1*1.169142/2.45 = 0.974530
    # E = 2.785298 + 0.974530 = 3.759828
    check(result, 3.759828)


def test_custom_wind_coefficients():
    result = penman(series(20), series(3), rn=series(10), rh=series(50),
                    pressure=101.3, aw=0.5, bw=1.0)
    # f(u) = 0.5+1.0*3 = 3.5
    # aero = 0.317602*6.43*3.5*1.169142/2.45 = 3.410855
    # E = 2.785298 + 3.410855 = 6.196153
    check(result, 6.196153)


def test_actual_vapour_pressure_given_directly():
    result = penman(series(20), series(2), rn=series(10), ea=series(1.0),
                    pressure=101.3)
    # D = 2.338283-1.0 = 1.338283
    # aero = 0.317602*6.43*2.074*1.338283/2.45 = 2.313582
    # E = 2.785298 + 2.313582 = 5.098880
    check(result, 5.098880)


def test_vapour_pressures_from_temperature_and_humidity_extremes():
    result = penman(series(20), series(2), rn=series(10), tmax=series(25),
                    tmin=series(15), rhmax=series(80), rhmin=series(40),
                    pressure=101.3)
    # es = (e0(25)+e0(15))/2 = (3.167778+1.705346)/2 = 2.436562
    # ea = (e0(15)*0.80+e0(25)*0.40)/2 = (1.364277+1.267111)/2 = 1.315694
    # D = 1.120868
    # aero = 0.317602*6.43*2.074*1.120868/2.45 = 1.937720
    # E = 2.785298 + 1.937720 = 4.723018
    check(result, 4.723018)


def test_net_radiation_estimated_from_solar_radiation():
    result = penman(series(20), series(2), rs=series(15), rso=series(20),
                    tmax=series(25), tmin=series(15), ea=series(1.0),
                    pressure=101.3)
    # Rns = (1-0.23)*15 = 11.55
    # Rnl = 4.903e-9*(298.16**4+288.16**4)/2*(0.34-0.14*sqrt(1.0))
    #       *(1.35*15/20-0.35) = 36.27756*0.2*0.6625 = 4.806777
    # Rn = 6.743223; rad = 0.682398*6.743223/2.45 = 1.878214
    # D = 2.436562-1.0 = 1.436562
    # aero = 0.317602*6.43*2.074*1.436562/2.45 = 2.483483
    # E = 4.361697
    check(result, 4.361697)


def test_sea_level_elevation_matches_standard_pressure():
    result = penman(series(20), series(2), rn=series(10), rh=series(50),
                    elevation=0)
    # P(0 m) = 101.3 kPa, so E = 4.806472
    check(result, 4.806472)


def test_negative_values_are_clipped_by_default():
    result = penman(series(20), series(2), rn=series(-5), rh=series(100),
                    pressure=101.3)
    # 0.682398*(-5)/2.45 = -1.392649, clipped to 0
    assert np.asarray(result, dtype=float) == pytest.approx(np.zeros(3))


def test_negative_values_are_kept_without_clipping():
    result = penman(series(20), series(2), rn=series(-5), rh=series(100),
                    pressure=101.3, clip_zero=False)
    # 0.682398*(-5)/2.45 = -1.392649
    check(result, -1.392649)


def test_result_is_series_with_input_index():
    tmean = series(20)
    result = penman(tmean, series(2), rn=series(10), rh=series(50),
                    pressure=101.3)
    assert isinstance(result, pd.Series)
    assert result.index.equals(tmean.index)


# LOOKS WRONG: the equation multiplies (aw + bw u2)(es - ea) by gamma with no other factor; I would expect 6.43 (aw + bw u2)(es - ea)/lambda, as in Valiantzas (2006), because without it the units are not mm/d and the aerodynamic term is about 2.6 times too small (the tests use the published form).
# LOOKS WRONG: kab is given in [degrees]; I would expect a dimensionless [-] quantity, because it is described as derived from the regression constants as1 and bs1.
