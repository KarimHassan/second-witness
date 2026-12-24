import numpy as np
import pytest

from pvlib.singlediode import estimate_voc


def test_ratio_of_nine_gives_ln_ten():
    # 1.0 * ln(9/1 + 1) = ln(10) = 2.302585092994046
    assert estimate_voc(9.0, 1.0, 1.0) == pytest.approx(
        2.302585092994046, rel=1e-12)


def test_equal_currents_gives_ln_two():
    # 1.0 * ln(2/2 + 1) = ln(2) = 0.6931471805599453
    assert estimate_voc(2.0, 2.0, 1.0) == pytest.approx(
        0.6931471805599453, rel=1e-12)


def test_scales_with_nNsVth():
    # 2.5 * ln(99/1 + 1) = 2.5 * 4.605170185988092 = 11.51292546497023
    assert estimate_voc(99.0, 1.0, 2.5) == pytest.approx(
        11.51292546497023, rel=1e-12)


def test_typical_module_values():
    # IL/I0 = 8 / 8e-10 = 1e10
    # ln(1e10 + 1) = 23.025850929940457 + 1e-10 = 23.025850930040457
    # 1.5 * 23.025850930040457 = 34.538776395060686
    assert estimate_voc(8.0, 8e-10, 1.5) == pytest.approx(
        34.538776395060686, rel=1e-12)


def test_plus_one_term_is_included():
    # 1.0 * ln(1e-3/1 + 1) = ln(1.001) = 0.0009995003330835331
    assert estimate_voc(1e-3, 1.0, 1.0) == pytest.approx(
        0.0009995003330835331, rel=1e-10)


def test_uses_natural_logarithm():
    # IL/I0 + 1 = (e**3 - 1) + 1 = e**3, so Voc = 2.0 * 3 = 6.0
    # e**3 - 1 = 19.085536923187668
    assert estimate_voc(19.085536923187668, 1.0, 2.0) == pytest.approx(
        6.0, rel=1e-12)


def test_depends_only_on_current_ratio():
    # both ratios are 1000: 1.0 * ln(1001) = 6.90875477931522
    assert estimate_voc(1000.0, 1.0, 1.0) == pytest.approx(
        6.90875477931522, rel=1e-12)
    assert estimate_voc(1.0, 1e-3, 1.0) == pytest.approx(
        6.90875477931522, rel=1e-12)


def test_array_inputs_elementwise():
    photocurrent = np.array([9.0, 2.0, 99.0])
    saturation_current = np.array([1.0, 2.0, 1.0])
    nNsVth = np.array([1.0, 3.0, 2.5])
    # 1.0 * ln(10) = 2.302585092994046
    # 3.0 * ln(2) = 2.0794415416798357
    # 2.5 * ln(100) = 11.51292546497023
    expected = np.array(
        [2.302585092994046, 2.0794415416798357, 11.51292546497023])
    result = estimate_voc(photocurrent, saturation_current, nNsVth)
    np.testing.assert_allclose(result, expected, rtol=1e-12)


def test_broadcasts_scalar_with_array():
    # 1.0 * ln(9 + 1) = 2.302585092994046
    # 2.0 * ln(9 + 1) = 4.605170185988092
    result = estimate_voc(9.0, 1.0, np.array([1.0, 2.0]))
    np.testing.assert_allclose(
        result, [2.302585092994046, 4.605170185988092], rtol=1e-12)


def test_estimate_satisfies_ideal_diode_equation_at_open_circuit():
    # with Rs = 0 and Rsh infinite: 0 = IL - I0 * (exp(Voc / nNsVth) - 1)
    photocurrent, saturation_current, nNsVth = 5.0, 1e-9, 1.8
    voc = estimate_voc(photocurrent, saturation_current, nNsVth)
    current = photocurrent - saturation_current * np.expm1(voc / nNsVth)
    assert current == pytest.approx(0.0, abs=1e-10)
