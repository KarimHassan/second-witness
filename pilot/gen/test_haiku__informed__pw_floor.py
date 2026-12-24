# generated: haiku / informed / pw-floor
# NOTE: The implementation ends with np.minimum(pw, 0.1), which caps precipitable water at 0.1 cm.
# The documented equation (Eq. 1 with Eqs. 2, 4 and the e_s expression) has no such cap, and the
# docstring states the model is meant for PW of 1-3 cm. The tests below check the documented
# equation, so they are expected to fail on the current implementation wherever the true PW exceeds 0.1 cm.

import numpy as np
import pytest

from pvlib.atmosphere import gueymard94_pw


def test_known_value_20C_50pct():
    # T = 293.15 K, RH = 50 %, theta = 293.15/273.15 = 1.0732198
    # Hv = 0.4976 + 1.5265*1.0732198 + exp(13.6897*1.0732198 - 14.9188*1.0732198^3)
    #    = 0.4976 + 1.638286 + exp(14.692057 - 18.441736)
    #    = 0.4976 + 1.638286 + exp(-3.749679) = 0.4976 + 1.638286 + 0.023525 = 2.159411 km
    # 100/T = 0.3411273
    # e_s = exp(22.330 - 49.140*0.3411273 - 10.922*0.3411273^2 - 0.39015*2.9315)
    #     = exp(22.330 - 16.762998 - 1.270972 - 1.143725) = exp(3.152306) = 23.38994 mb
    # rho_v = 216.7 * 0.50 * 23.38994 / 293.15 = 8.645061 g/m^3
    # Pw = 0.1 * 2.159411 * 8.645061 = 1.866823 cm
    result = gueymard94_pw(20.0, 50.0)
    assert float(result) == pytest.approx(1.8668, rel=1e-3)


def test_known_value_0C_100pct():
    # T = 273.15 K, RH = 100 %, theta = 1
    # Hv = 0.4976 + 1.5265 + exp(13.6897 - 14.9188) = 2.0241 + exp(-1.2291) = 2.0241 + 0.292555 = 2.316655 km
    # 100/T = 0.3660992
    # e_s = exp(22.330 - 49.140*0.3660992 - 10.922*0.3660992^2 - 0.39015*2.7315)
    #     = exp(22.330 - 17.990115 - 1.463860 - 1.065695) = exp(1.810330) = 6.112466 mb
    # rho_v = 216.7 * 1.00 * 6.112466 / 273.15 = 4.849062 g/m^3
    # Pw = 0.1 * 2.316655 * 4.849062 = 1.123361 cm
    result = gueymard94_pw(0.0, 100.0)
    assert float(result) == pytest.approx(1.1234, rel=1e-3)


def test_result_exceeds_0p1_cm_for_typical_conditions():
    # Documented model gives Pw = 1.8668 cm at 20 C / 50 %, so the result must not be capped at 0.1 cm.
    # 1.8668 cm > 0.1 cm
    result = gueymard94_pw(20.0, 50.0)
    assert float(result) > 0.1


def test_zero_relative_humidity_gives_zero():
    # RH = 0 -> rho_v = 0 -> Pw = 0.1 * Hv * 0 = 0
    result = gueymard94_pw(20.0, 0.0)
    assert float(result) == pytest.approx(0.0, abs=1e-12)


def test_relative_humidity_is_percent_and_linear():
    # rho_v is proportional to RH, so Pw(20, 100) = 2 * Pw(20, 50) exactly.
    # Pw(20, 50) = 1.8668 cm -> Pw(20, 100) = 3.7336 cm
    half = float(gueymard94_pw(20.0, 50.0))
    full = float(gueymard94_pw(20.0, 100.0))
    assert full == pytest.approx(2.0 * half, rel=1e-12)


def test_increases_monotonically_with_relative_humidity():
    # At fixed T = 20 C, Pw is proportional to RH > 0, so it must strictly increase:
    # RH = 20, 40, 60, 80 % give 0.7467, 1.4935, 2.2402, 2.9869 cm (each = 0.037336 * RH)
    rh = np.array([20.0, 40.0, 60.0, 80.0])
    pw = gueymard94_pw(20.0, rh)
    assert np.all(np.diff(pw) > 0)


def test_increases_monotonically_with_temperature():
    # At fixed RH = 50 %, saturation vapour density rises steeply with T, so Pw increases with T
    # over 0-30 C (roughly 1.12 cm at 0 C with 100 % RH, 1.87 cm at 20 C with 50 % RH).
    temps = np.array([0.0, 10.0, 20.0, 30.0])
    pw = gueymard94_pw(temps, 50.0)
    assert np.all(np.diff(pw) > 0)


def test_array_input_matches_scalar_calls():
    # Element-wise evaluation must agree with scalar evaluation.
    # Scalar values: Pw(20, 50) = 1.8668 cm, Pw(0, 100) = 1.1234 cm
    temps = np.array([20.0, 0.0])
    rhs = np.array([50.0, 100.0])
    pw = gueymard94_pw(temps, rhs)
    assert pw[0] == pytest.approx(float(gueymard94_pw(20.0, 50.0)), rel=1e-12)
    assert pw[1] == pytest.approx(float(gueymard94_pw(0.0, 100.0)), rel=1e-12)


def test_output_shape_matches_input_shape():
    # Element-wise model: output shape equals input shape (2x2 here).
    temps = np.full((2, 2), 15.0)
    rhs = np.full((2, 2), 60.0)
    pw = gueymard94_pw(temps, rhs)
    assert np.shape(pw) == (2, 2)
