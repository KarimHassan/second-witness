# generated: haiku / doc-only / psychrolib.GetHumRatioFromVapPres
import numpy as np
import pytest
import psychrolib

psychrolib.SetUnitSystem(psychrolib.SI)
from psychrolib import GetHumRatioFromVapPres

# ASHRAE Handbook - Fundamentals (2017) ch. 1 eqn 20:
#   W = 0.621945 * pw / (p - pw)
# where pw is water vapour partial pressure [Pa] and p is total pressure [Pa].
MOLAR_RATIO = 0.621945
REL = 1e-6


def ashrae_w(pw, p):
    return MOLAR_RATIO * pw / (p - pw)


def test_zero_vapour_pressure_gives_zero_humidity_ratio():
    # pw = 0 -> W = 0.621945 * 0 / (101325 - 0) = 0
    assert GetHumRatioFromVapPres(0.0, 101325.0) == pytest.approx(0.0, abs=1e-12)


def test_standard_atmosphere_1000_Pa_vapour():
    # W = 0.621945 * 1000 / (101325 - 1000)
    #   = 621.945 / 100325
    #   = 0.00619930 (approx)
    expected = 0.621945 * 1000.0 / (101325.0 - 1000.0)
    assert expected == pytest.approx(0.0061993, rel=1e-5)
    assert GetHumRatioFromVapPres(1000.0, 101325.0) == pytest.approx(expected, rel=REL)


def test_standard_atmosphere_2000_Pa_vapour():
    # W = 0.621945 * 2000 / (101325 - 2000)
    #   = 1243.89 / 99325
    #   = 0.0125234 (approx)
    expected = 0.621945 * 2000.0 / (101325.0 - 2000.0)
    assert expected == pytest.approx(0.0125234, rel=1e-5)
    assert GetHumRatioFromVapPres(2000.0, 101325.0) == pytest.approx(expected, rel=REL)


def test_saturation_like_vapour_pressure_20C():
    # pw ~ 2339 Pa (saturation at 20 C), p = 101325 Pa
    # W = 0.621945 * 2339 / (101325 - 2339)
    #   = 1454.8 / 98986
    #   = 0.014697 (approx)
    expected = 0.621945 * 2339.0 / (101325.0 - 2339.0)
    assert expected == pytest.approx(0.014697, rel=1e-4)
    assert GetHumRatioFromVapPres(2339.0, 101325.0) == pytest.approx(expected, rel=REL)


def test_half_pressure_vapour_gives_molar_ratio():
    # pw = p/2 -> W = 0.621945 * (p/2) / (p - p/2) = 0.621945 * (p/2) / (p/2) = 0.621945
    p = 100000.0
    assert GetHumRatioFromVapPres(p / 2.0, p) == pytest.approx(MOLAR_RATIO, rel=REL)


def test_one_third_pressure_vapour_gives_half_molar_ratio():
    # pw = p/3 -> W = 0.621945 * (p/3) / (2p/3) = 0.621945 / 2 = 0.3109725
    p = 90000.0
    assert GetHumRatioFromVapPres(p / 3.0, p) == pytest.approx(MOLAR_RATIO / 2.0, rel=REL)


def test_matches_formula_across_range():
    p = 101325.0
    for pw in [100.0, 500.0, 1500.0, 3000.0, 5000.0, 10000.0]:
        assert GetHumRatioFromVapPres(pw, p) == pytest.approx(ashrae_w(pw, p), rel=REL)


def test_increases_with_vapour_pressure():
    p = 101325.0
    pws = [0.0, 500.0, 1000.0, 2000.0, 4000.0, 8000.0]
    values = [GetHumRatioFromVapPres(pw, p) for pw in pws]
    assert all(a < b for a, b in zip(values, values[1:]))


def test_decreases_with_total_pressure_at_fixed_vapour_pressure():
    # Same pw, lower total pressure -> larger W (denominator p - pw shrinks)
    pw = 2000.0
    w_high = GetHumRatioFromVapPres(pw, 101325.0)
    w_low = GetHumRatioFromVapPres(pw, 90000.0)
    assert w_low > w_high


def test_scale_invariance_of_pressures():
    # W(k*pw, k*p) = 0.621945 * k*pw / (k*p - k*pw) = W(pw, p)
    pw, p, k = 1500.0, 101325.0, 3.7
    assert GetHumRatioFromVapPres(k * pw, k * p) == pytest.approx(
        GetHumRatioFromVapPres(pw, p), rel=REL
    )


def test_non_negative_for_physical_inputs():
    p = 101325.0
    for pw in [0.0, 10.0, 1000.0, 5000.0, 50000.0]:
        assert GetHumRatioFromVapPres(pw, p) >= 0.0


def test_accepts_numpy_float64_inputs():
    pw = np.float64(1000.0)
    p = np.float64(101325.0)
    expected = 0.621945 * 1000.0 / (101325.0 - 1000.0)
    assert GetHumRatioFromVapPres(pw, p) == pytest.approx(expected, rel=REL)
