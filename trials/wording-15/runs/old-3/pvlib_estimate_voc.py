import numpy as np
import pytest

from pvlib.singlediode import estimate_voc


def test_unit_ratio_gives_ln_2():
    # 1 * ln(1/1 + 1) = ln(2) = 0.6931471805599453
    assert estimate_voc(1.0, 1.0, 1.0) == pytest.approx(
        0.6931471805599453, rel=1e-12)


def test_natural_logarithm_and_linear_factor():
    # 2 * ln(9/1 + 1) = 2 * ln(10) = 2 * 2.302585092994046 = 4.605170185988092
    assert estimate_voc(9.0, 1.0, 2.0) == pytest.approx(
        4.605170185988092, rel=1e-12)


def test_typical_module_values():
    # IL/I0 = 8 / 8e-10 = 1e10
    # ln(1e10 + 1) = 23.025850929940457 + 1e-10 = 23.025850930040457
    # 1.5 * 23.025850930040457 = 34.538776395060686
    assert estimate_voc(8.0, 8e-10, 1.5) == pytest.approx(
        34.538776395060686, rel=1e-12)


def test_plus_one_is_included_for_small_ratio():
    # IL/I0 = 1e-9 / 1e-6 = 1e-3
    # ln(1.001) = 1e-3 - 5e-7 + 3.333333e-10 - 2.5e-13 = 0.000999500333083533
    assert estimate_voc(1e-9, 1e-6, 1.0) == pytest.approx(
        0.000999500333083533, rel=1e-9)


def test_zero_photocurrent_gives_zero_voltage():
    # 1.3 * ln(0/1e-9 + 1) = 1.3 * ln(1) = 0
    assert estimate_voc(0.0, 1e-9, 1.3) == pytest.approx(0.0, abs=1e-15)


def test_array_photocurrent():
    # ln(1 + 1) = ln(2) = 0.6931471805599453
    # ln(3 + 1) = ln(4) = 1.3862943611198906
    # ln(7 + 1) = ln(8) = 2.0794415416798357
    result = estimate_voc(np.array([1.0, 3.0, 7.0]), 1.0, 1.0)
    np.testing.assert_allclose(
        result,
        [0.6931471805599453, 1.3862943611198906, 2.0794415416798357],
        rtol=1e-12)


def test_all_array_inputs_are_elementwise():
    # 0.5 * ln(3/1 + 1) = 0.5 * ln(4) = 0.6931471805599453
    # 2.0 * ln(2/2 + 1) = 2 * ln(2)   = 1.3862943611198906
    # 3.0 * ln(14/2 + 1) = 3 * ln(8)  = 6.238324625039507
    result = estimate_voc(np.array([3.0, 2.0, 14.0]),
                          np.array([1.0, 2.0, 2.0]),
                          np.array([0.5, 2.0, 3.0]))
    np.testing.assert_allclose(
        result,
        [0.6931471805599453, 1.3862943611198906, 6.238324625039507],
        rtol=1e-12)


def test_result_satisfies_ideal_diode_equation_at_open_circuit():
    # With Rs = 0 and Rsh infinite, open circuit means
    # 0 = IL - I0 * (exp(Voc / nNsVth) - 1), so the diode current equals IL
    photocurrent, saturation_current, nNsVth = 5.0, 2e-9, 1.8
    voc = estimate_voc(photocurrent, saturation_current, nNsVth)
    diode_current = saturation_current * np.expm1(voc / nNsVth)
    assert diode_current == pytest.approx(photocurrent, rel=1e-10)
