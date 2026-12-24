import numpy as np
import pytest

from pvlib.singlediode import estimate_voc


def test_unit_ratio():
    # 1.0 * ln(1/1 + 1) = ln 2 = 0.6931471805599453
    assert estimate_voc(1.0, 1.0, 1.0) == pytest.approx(0.6931471805599453, rel=1e-12)


def test_scales_with_nNsVth():
    # 2.0 * ln(3/1 + 1) = 2 * 1.3862943611198906 = 2.772588722239781
    assert estimate_voc(3.0, 1.0, 2.0) == pytest.approx(2.772588722239781, rel=1e-12)


def test_uses_natural_logarithm():
    # 1.5 * ln(9/1 + 1) = 1.5 * 2.302585092994046 = 3.453877639491069
    assert estimate_voc(9.0, 1.0, 1.5) == pytest.approx(3.453877639491069, rel=1e-12)


def test_typical_module_values():
    # ratio = 7 / 6e-7 = 11666666.666666666
    # ln(ratio + 1) = 7*ln(10) + ln(7/6) + ln(1 + 6e-7/7)
    #               = 16.11809565095832 + 0.15415067982725836 + 0.000000085714282
    #               = 16.27224641649986
    # 0.5 * 16.27224641649986 = 8.13612320824993
    assert estimate_voc(7.0, 6e-7, 0.5) == pytest.approx(8.13612320824993, rel=1e-10)


def test_constructed_ratio_gives_integer_logarithm():
    # IL/I0 = e^20 - 1, so ln(IL/I0 + 1) = 20; 1.3 * 20 = 26.0
    saturation_current = 1e-9
    photocurrent = saturation_current * (np.exp(20.0) - 1.0)
    result = estimate_voc(photocurrent, saturation_current, 1.3)
    assert result == pytest.approx(26.0, rel=1e-12)


def test_zero_photocurrent_gives_zero_voltage():
    # 1.5 * ln(0/1e-9 + 1) = 1.5 * ln(1) = 0
    assert estimate_voc(0.0, 1e-9, 1.5) == pytest.approx(0.0, abs=1e-12)


def test_depends_only_on_current_ratio():
    # both ratios are 3, so both equal 1.0 * ln(4) = 1.3862943611198906
    assert estimate_voc(3.0, 1.0, 1.0) == pytest.approx(1.3862943611198906, rel=1e-12)
    assert estimate_voc(3e-6, 1e-6, 1.0) == pytest.approx(1.3862943611198906, rel=1e-12)


def test_ideal_diode_current_is_zero_at_estimate():
    # ideal device: I = IL - I0*(exp(V/nNsVth) - 1) = 0 at V = Voc
    photocurrent, saturation_current, nNsVth = 5.0, 1e-10, 1.8
    voc = estimate_voc(photocurrent, saturation_current, nNsVth)
    current = photocurrent - saturation_current * np.expm1(voc / nNsVth)
    assert current == pytest.approx(0.0, abs=1e-9)


def test_array_inputs():
    photocurrent = np.array([1.0, 3.0, 9.0])
    saturation_current = np.array([1.0, 1.0, 1.0])
    nNsVth = np.array([1.0, 2.0, 1.5])
    # [ln 2, 2*ln 4, 1.5*ln 10]
    expected = np.array([0.6931471805599453, 2.772588722239781,
                         3.453877639491069])
    result = estimate_voc(photocurrent, saturation_current, nNsVth)
    np.testing.assert_allclose(result, expected, rtol=1e-12)


def test_broadcasts_scalar_with_array():
    # 2.0 * [ln(1+1), ln(3+1)] = [1.3862943611198906, 2.772588722239781]
    result = estimate_voc(np.array([1.0, 3.0]), 1.0, 2.0)
    expected = np.array([1.3862943611198906, 2.772588722239781])
    np.testing.assert_allclose(result, expected, rtol=1e-12)
