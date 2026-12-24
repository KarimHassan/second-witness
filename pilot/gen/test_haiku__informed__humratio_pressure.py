# generated: haiku / informed / humratio-pressure
import numpy as np
import pytest

import psychrolib
from psychrolib import GetHumRatioFromVapPres

psychrolib.SetUnitSystem(psychrolib.SI)

# Documented equation (ASHRAE Fundamentals 2017, ch. 1, eqn 20):
#     W = 0.621945 * pw / (P - pw)
# where pw = partial pressure of water vapour [Pa], P = total pressure [Pa].


def test_humidity_ratio_simple_exact_values():
    # pw = 1000 Pa, P = 2000 Pa
    # W = 0.621945 * 1000 / (2000 - 1000) = 621.945 / 1000 = 0.621945
    assert GetHumRatioFromVapPres(1000.0, 2000.0) == pytest.approx(0.621945, rel=1e-12)


def test_humidity_ratio_second_exact_value():
    # pw = 500 Pa, P = 1500 Pa
    # W = 0.621945 * 500 / (1500 - 500) = 310.9725 / 1000 = 0.3109725
    assert GetHumRatioFromVapPres(500.0, 1500.0) == pytest.approx(0.3109725, rel=1e-12)


def test_humidity_ratio_standard_atmosphere_small_vapour_pressure():
    # pw = 1000 Pa, P = 101325 Pa
    # denominator = 101325 - 1000 = 100325
    # W = 0.621945 * 1000 / 100325 = 621.945 / 100325 ≈ 0.00619930
    expected = 621.945 / 100325.0
    assert GetHumRatioFromVapPres(1000.0, 101325.0) == pytest.approx(expected, rel=1e-6)


def test_humidity_ratio_near_saturation_20C():
    # pw = 2339 Pa (approx. saturation at 20 °C), P = 101325 Pa
    # numerator = 0.621945 * 2339 = 1454.729855
    # denominator = 101325 - 2339 = 98986
    # W = 1454.729855 / 98986 ≈ 0.01469632
    expected = (0.621945 * 2339.0) / (101325.0 - 2339.0)
    assert GetHumRatioFromVapPres(2339.0, 101325.0) == pytest.approx(expected, rel=1e-6)


def test_humidity_ratio_half_pressure_is_independent_of_total_pressure():
    # If pw = P/2, then pw / (P - pw) = (P/2) / (P/2) = 1,
    # so W = 0.621945 * 1 = 0.621945 for every P.
    for P in np.array([1000.0, 50000.0, 101325.0, 200000.0]):
        pw = P / 2.0
        assert GetHumRatioFromVapPres(pw, P) == pytest.approx(0.621945, rel=1e-12)


def test_humidity_ratio_increases_with_vapour_pressure():
    # For fixed P, W = 0.621945 * pw / (P - pw) is strictly increasing in pw on [0, P).
    P = 101325.0
    pws = np.linspace(100.0, 5000.0, 50)
    ws = np.array([GetHumRatioFromVapPres(pw, P) for pw in pws])
    assert np.all(np.diff(ws) > 0)


def test_humidity_ratio_zero_vapour_pressure_is_zero_within_floor():
    # pw = 0 => W = 0.621945 * 0 / P = 0.
    # The implementation applies a minimum floor, so the returned value must be
    # non-negative and effectively zero.
    result = GetHumRatioFromVapPres(0.0, 101325.0)
    assert result >= 0.0
    assert result == pytest.approx(0.0, abs=1e-6)


def test_humidity_ratio_negative_vapour_pressure_raises():
    with pytest.raises(ValueError):
        GetHumRatioFromVapPres(-1.0, 101325.0)
