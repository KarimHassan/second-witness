import numpy as np
import pytest

from pvlib.singlediode import estimate_voc


def test_unit_thermal_voltage():
    # 1.0 * ln(3/1 + 1) = ln(4) = 1.3862943611198906
    assert estimate_voc(3.0, 1.0, 1.0) == pytest.approx(
        1.3862943611198906, rel=1e-12)


def test_half_thermal_voltage():
    # 0.5 * ln(9/1 + 1) = 0.5 * 2.302585092994046 = 1.151292546497023
    assert estimate_voc(9.0, 1.0, 0.5) == pytest.approx(
        1.151292546497023, rel=1e-12)


def test_typical_module_values():
    # IL/I0 = 8 / 8e-10 = 1e10
    # ln(1e10 + 1) = 23.025850929940457 + 1e-10 = 23.025850930040457
    # 1.5 * 23.025850930040457 = 34.538776395060686
    assert estimate_voc(8.0, 8e-10, 1.5) == pytest.approx(
        34.538776395060686, rel=1e-12)


def test_photocurrent_smaller_than_saturation_current():
    # 1.0 * ln(1/2 + 1) = ln(1.5) = 0.4054651081081644
    assert estimate_voc(1.0, 2.0, 1.0) == pytest.approx(
        0.4054651081081644, rel=1e-12)


def test_zero_photocurrent_gives_zero_voltage():
    # 1.5 * ln(0/1e-10 + 1) = 1.5 * ln(1) = 0
    assert estimate_voc(0.0, 1e-10, 1.5) == pytest.approx(0.0, abs=1e-12)


def test_array_photocurrent():
    result = estimate_voc(np.array([1.0, 3.0, 7.0]), 1.0, 2.0)
    # 2*ln(2) = 1.3862943611198906
    # 2*ln(4) = 2.772588722239781
    # 2*ln(8) = 4.1588830833596715
    expected = np.array([1.3862943611198906,
                         2.772588722239781,
                         4.1588830833596715])
    np.testing.assert_allclose(result, expected, rtol=1e-12)


def test_broadcasting_of_all_arguments():
    photocurrent = np.array([[1.0], [3.0]])
    saturation_current = np.array([1.0, 1.0])
    nNsVth = np.array([1.0, 2.0])
    result = estimate_voc(photocurrent, saturation_current, nNsVth)
    # row 0: 1*ln(2) = 0.6931471805599453, 2*ln(2) = 1.3862943611198906
    # row 1: 1*ln(4) = 1.3862943611198906, 2*ln(4) = 2.772588722239781
    expected = np.array([[0.6931471805599453, 1.3862943611198906],
                         [1.3862943611198906, 2.772588722239781]])
    assert np.shape(result) == (2, 2)
    np.testing.assert_allclose(result, expected, rtol=1e-12)


def test_depends_only_on_current_ratio():
    # 5/1 = 5e-9/1e-9 = 5, so both equal 1.2 * ln(6)
    # 1.2 * 1.791759469228055 = 2.150111363073666
    assert estimate_voc(5.0, 1.0, 1.2) == pytest.approx(
        2.150111363073666, rel=1e-12)
    assert estimate_voc(5e-9, 1e-9, 1.2) == pytest.approx(
        2.150111363073666, rel=1e-12)


def test_result_satisfies_ideal_diode_equation_at_open_circuit():
    photocurrent = 6.0
    saturation_current = 2e-9
    nNsVth = 1.8
    voc = estimate_voc(photocurrent, saturation_current, nNsVth)
    # with Rs = 0 and Rsh infinite: I = IL - I0*(exp(V/nNsVth) - 1) = 0
    current = photocurrent - saturation_current * np.expm1(voc / nNsVth)
    assert current == pytest.approx(0.0, abs=1e-9)
