# generated: haiku / doc-only / atmosphere.gueymard94_pw
import numpy as np
import pytest

from pvlib.atmosphere import gueymard94_pw


# Hand-derived reference values. Arithmetic is shown in comments.
# Relative tolerance 2e-3 covers rounding in the hand calculation.
REL_TOL = 2e-3


def test_zero_humidity_gives_zero_precipitable_water():
    # rho_v = 216.7 * 0 * e_s / T = 0, so Pw = 0.1 * H_v * 0 = 0
    assert gueymard94_pw(20.0, 0.0) == pytest.approx(0.0, abs=1e-12)


def test_known_value_20C_50pct():
    # T = 293.15 K, T/273.15 = 1.073220
    # H_v = 0.4976 + 1.5265*1.073220 + exp(13.6897*1.073220 - 14.9188*1.073220^3)
    #     = 0.4976 + 1.638280 + exp(14.692053 - 18.441750)
    #     = 0.4976 + 1.638280 + exp(-3.749697)
    #     = 0.4976 + 1.638280 + 0.023525 = 2.159405 km
    # ln(e_s) = 22.330 - 49.140*(100/293.15) - 10.922*(100/293.15)^2 - 0.39015*(293.15/100)
    #         = 22.330 - 16.76274 - 1.270937 - 1.143755 = 3.152568
    # e_s = exp(3.152568) = 23.3958 mb
    # rho_v = 216.7 * (50/100) * 23.3958 / 293.15 = 8.64764 g/m^3
    # Pw = 0.1 * 2.159405 * 8.64764 = 1.8674 cm
    assert gueymard94_pw(20.0, 50.0) == pytest.approx(1.8674, rel=REL_TOL)


def test_known_value_0C_100pct():
    # T = 273.15 K, T/273.15 = 1
    # H_v = 0.4976 + 1.5265 + exp(13.6897 - 14.9188) = 2.0241 + exp(-1.2291) = 2.316651 km
    # ln(e_s) = 22.330 - 49.140*(100/273.15) - 10.922*(100/273.15)^2 - 0.39015*(273.15/100)
    #         = 22.330 - 17.98740 - 1.463476 - 1.065695 = 1.813429
    # e_s = exp(1.813429) = 6.13143 mb
    # rho_v = 216.7 * 1.0 * 6.13143 / 273.15 = 4.86392 g/m^3
    # Pw = 0.1 * 2.316651 * 4.86392 = 1.1268 cm
    assert gueymard94_pw(0.0, 100.0) == pytest.approx(1.1268, rel=REL_TOL)


def test_linear_in_relative_humidity():
    # rho_v is proportional to R_H with T fixed, so Pw(T, 75) = 0.75 * Pw(T, 100)
    # 0.75 * Pw(20, 100) = 0.75 * 2 * Pw(20, 50)
    full = gueymard94_pw(20.0, 100.0)
    assert gueymard94_pw(20.0, 75.0) == pytest.approx(0.75 * full, rel=1e-12)
    assert gueymard94_pw(20.0, 50.0) == pytest.approx(0.5 * full, rel=1e-12)


def test_increases_with_relative_humidity():
    # e_s and T are fixed, so rho_v and Pw rise with R_H
    rh = np.linspace(1.0, 100.0, 50)
    pw = gueymard94_pw(15.0, rh)
    assert np.all(np.diff(pw) > 0)


def test_increases_with_air_temperature():
    # At fixed R_H, higher T raises e_s faster than the 1/T factor lowers rho_v,
    # and H_v grows with T, so Pw is increasing over a typical range
    temps = np.linspace(-20.0, 40.0, 61)
    pw = gueymard94_pw(temps, 50.0)
    assert np.all(np.diff(pw) > 0)


def test_typical_range_is_physical():
    # Gueymard's model is stated to be useful for PW of 1-3 cm.
    # At 20 C, 50 % RH the value is 1.8674 cm (see above), inside that range.
    pw = gueymard94_pw(20.0, 50.0)
    assert 1.0 < pw < 3.0


def test_array_input_matches_scalar_calls():
    temps = np.array([-5.0, 0.0, 10.0, 25.0])
    rhs = np.array([30.0, 60.0, 90.0, 100.0])
    vec = gueymard94_pw(temps, rhs)
    assert vec.shape == temps.shape
    for i in range(temps.size):
        assert vec[i] == pytest.approx(gueymard94_pw(temps[i], rhs[i]), rel=1e-12)


def test_output_is_finite_and_nonnegative_over_valid_inputs():
    temps = np.linspace(-30.0, 45.0, 31)
    rhs = np.linspace(0.0, 100.0, 21)
    tt, rr = np.meshgrid(temps, rhs)
    pw = gueymard94_pw(tt, rr)
    assert np.all(np.isfinite(pw))
    assert np.all(pw >= 0.0)
