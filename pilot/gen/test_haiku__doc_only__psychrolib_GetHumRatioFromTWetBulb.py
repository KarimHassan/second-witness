# generated: haiku / doc-only / psychrolib.GetHumRatioFromTWetBulb
import pytest
import psychrolib
from psychrolib import GetHumRatioFromTWetBulb

psychrolib.SetUnitSystem(psychrolib.SI)

# Reference equations (ASHRAE Handbook - Fundamentals 2017, ch. 1):
#   W*s = 0.621945 * f * p_ws / (P - f * p_ws)          (saturation humidity ratio)
#   W   = [(2501 - 2.326 t*) W*s - 1.006 (t - t*)] / (2501 + 1.86 t - 4.186 t*)
# t = dry-bulb (C), t* = wet-bulb (C), P = pressure (Pa), p_ws = saturation vapour pressure (Pa).
# Saturation vapour pressures used below: p_ws(10 C) = 1228.1 Pa, p_ws(15 C) = 1705.3 Pa,
# p_ws(20 C) = 2339.2 Pa, p_ws(30 C) = 4246.0 Pa. Enhancement factor f is ~1.000 to ~1.004
# at these conditions, so the expected values carry a tolerance of 1e-4 to cover that spread.

STANDARD_PRESSURE = 101325.0  # Pa
ABS_TOL = 1e-4


def test_equal_bulbs_20C_returns_saturation_humidity_ratio():
    # t = t* = 20 C, P = 101325 Pa
    # W*s = 0.621945 * 2339.2 / (101325 - 2339.2)
    #     = 1454.85 / 98985.8
    #     = 0.014697 (f = 1), 0.014757 (f = 1.004)  -> expected ~0.01473
    W = GetHumRatioFromTWetBulb(20.0, 20.0, STANDARD_PRESSURE)
    assert W == pytest.approx(0.01473, abs=ABS_TOL)


def test_equal_bulbs_30C_returns_saturation_humidity_ratio():
    # t = t* = 30 C, P = 101325 Pa
    # W*s = 0.621945 * 4246.0 / (101325 - 4246.0)
    #     = 2640.5 / 97079.0
    #     = 0.027200 (f = 1), ~0.027327 (f = 1.0043)  -> expected ~0.02726
    W = GetHumRatioFromTWetBulb(30.0, 30.0, STANDARD_PRESSURE)
    assert W == pytest.approx(0.02726, abs=ABS_TOL)


def test_dry_bulb_25C_wet_bulb_15C_sea_level():
    # t = 25 C, t* = 15 C, P = 101325 Pa
    # W*s(15 C) = 0.621945 * 1705.3 / (101325 - 1705.3) = 1060.5 / 99619.7 = 0.010647 .. 0.010684
    # Numerator:   (2501 - 2.326*15) * W*s - 1.006*(25 - 15)
    #            = 2466.11 * 0.010665 - 10.06 = 26.30 - 10.06 = 16.24  (range 16.19 .. 16.29)
    # Denominator: 2501 + 1.86*25 - 4.186*15 = 2501 + 46.50 - 62.79 = 2484.71
    # W = 16.24 / 2484.71 = 0.006537  (range 0.006518 .. 0.006555) -> expected 0.00654
    W = GetHumRatioFromTWetBulb(25.0, 15.0, STANDARD_PRESSURE)
    assert W == pytest.approx(0.00654, abs=ABS_TOL)


def test_dry_bulb_25C_wet_bulb_10C_sea_level():
    # t = 25 C, t* = 10 C, P = 101325 Pa
    # W*s(10 C) = 0.621945 * 1228.1 / (101325 - 1228.1) = 763.8 / 100096.9 = 0.007630
    # Numerator:   (2501 - 23.26) * 0.007630 - 1.006*15 = 18.906 - 15.090 = 3.816
    # Denominator: 2501 + 46.50 - 41.86 = 2505.64
    # W = 3.816 / 2505.64 = 0.001523 -> expected 0.00152
    W = GetHumRatioFromTWetBulb(25.0, 10.0, STANDARD_PRESSURE)
    assert W == pytest.approx(0.00152, abs=ABS_TOL)


def test_humidity_ratio_below_saturation_when_wet_bulb_below_dry_bulb():
    # With t > t*, the result must lie below the saturation humidity ratio at t*.
    # t = 25 C, t* = 15 C: W = 0.00654 and W*s(15 C) = 0.01066, so W < W*s.
    W = GetHumRatioFromTWetBulb(25.0, 15.0, STANDARD_PRESSURE)
    W_sat_at_wet_bulb = 0.621945 * 1705.3 / (STANDARD_PRESSURE - 1705.3)  # = 0.010647
    assert 0.0 < W < W_sat_at_wet_bulb


def test_humidity_ratio_increases_with_wet_bulb_at_fixed_dry_bulb():
    # t = 25 C fixed; t* = 10, 15, 20 C.
    # Values from the examples above: W(10) = 0.00152, W(15) = 0.00654.
    # W(20): W*s(20) = 0.014697..0.014757; numerator = 2454.0*0.01472 - 1.006*5 = 36.13 - 5.03 = 31.10
    #        denominator = 2501 + 46.50 - 83.72 = 2463.78; W = 31.10 / 2463.78 = 0.01262
    w10 = GetHumRatioFromTWetBulb(25.0, 10.0, STANDARD_PRESSURE)
    w15 = GetHumRatioFromTWetBulb(25.0, 15.0, STANDARD_PRESSURE)
    w20 = GetHumRatioFromTWetBulb(25.0, 20.0, STANDARD_PRESSURE)
    assert w10 < w15 < w20
    assert w20 == pytest.approx(0.01262, abs=ABS_TOL)


def test_humidity_ratio_decreases_with_pressure_at_fixed_temperatures():
    # W*s = 0.621945 * p_ws / (P - p_ws) decreases as P increases, so W must decrease too.
    # Lower pressure (e.g. 90000 Pa, higher altitude) must give a larger humidity ratio.
    W_high_p = GetHumRatioFromTWetBulb(25.0, 15.0, STANDARD_PRESSURE)  # 101325 Pa
    W_low_p = GetHumRatioFromTWetBulb(25.0, 15.0, 90000.0)              # 90000 Pa
    assert W_low_p > W_high_p
    assert W_low_p > 0.0
