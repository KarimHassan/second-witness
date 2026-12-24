import numpy as np
import pytest

from pvlib.singlediode import estimate_voc


def test_unit_ratio_gives_log_two():
    # IL/I0 = 1, so V = 2 * ln(1 + 1) = 2 * 0.6931471805599453
    expected = 1.3862943611198906
    assert estimate_voc(1e-3, 1e-3, 2.0) == pytest.approx(expected, rel=1e-12)


def test_ratio_nine_uses_natural_log():
    # V = 1 * ln(9 + 1) = ln(10) = 2.302585092994046
    expected = 2.302585092994046
    assert estimate_voc(9.0, 1.0, 1.0) == pytest.approx(expected, rel=1e-12)


def test_typical_module_values():
    # IL/I0 + 1 = 8e9 + 1
    # ln = ln(8) + 9*ln(10) + 1.25e-10
    #    = 2.0794415416798357 + 20.72326583694641 + 0.000000000125
    #    = 22.802707378751246
    # V = 1.5 * 22.802707378751246 = 34.20406106812687
    expected = 34.20406106812687
    assert estimate_voc(8.0, 1e-9, 1.5) == pytest.approx(expected, rel=1e-12)


def test_zero_photocurrent_gives_zero_voltage():
    # V = 1.5 * ln(0/1e-9 + 1) = 1.5 * ln(1) = 0
    assert estimate_voc(0.0, 1e-9, 1.5) == pytest.approx(0.0, abs=1e-12)


def test_array_photocurrent():
    photocurrent = np.array([1.0, 3.0, 9.0])
    # V = 2*ln(2), 2*ln(4), 2*ln(10)
    expected = np.array([1.3862943611198906,
                         2.772588722239781,
                         4.605170185988092])
    result = estimate_voc(photocurrent, 1.0, 2.0)
    np.testing.assert_allclose(result, expected, rtol=1e-12)


def test_all_array_inputs_are_elementwise():
    photocurrent = np.array([3.0, 2.0])
    saturation_current = np.array([1.0, 2.0])
    nNsVth = np.array([0.5, 3.0])
    # 0.5*ln(3/1 + 1) = 0.5*ln(4) = 0.6931471805599453
    # 3*ln(2/2 + 1) = 3*ln(2) = 2.0794415416798357
    expected = np.array([0.6931471805599453, 2.0794415416798357])
    result = estimate_voc(photocurrent, saturation_current, nNsVth)
    np.testing.assert_allclose(result, expected, rtol=1e-12)


def test_voltage_is_proportional_to_nNsVth():
    # V(3.0) / V(1.0) = 3, since nNsVth multiplies the logarithm
    low = estimate_voc(5.0, 1e-10, 1.0)
    high = estimate_voc(5.0, 1e-10, 3.0)
    assert high == pytest.approx(3.0 * low, rel=1e-12)


def test_depends_only_on_current_ratio():
    # both ratios are 9, so both give 1.2*ln(10) = 2.763102111592855
    expected = 2.763102111592855
    assert estimate_voc(9.0, 1.0, 1.2) == pytest.approx(expected, rel=1e-12)
    assert estimate_voc(9e-6, 1e-6, 1.2) == pytest.approx(expected, rel=1e-12)


def test_satisfies_ideal_diode_open_circuit_condition():
    photocurrent, saturation_current, nNsVth = 6.0, 5e-10, 1.8
    voc = estimate_voc(photocurrent, saturation_current, nNsVth)
    # at open circuit: I = IL - I0*(exp(V/nNsVth) - 1) = 0
    current = photocurrent - saturation_current * np.expm1(voc / nNsVth)
    assert current == pytest.approx(0.0, abs=1e-9)

# WORDING: "searches for ``i`` of ``v``" reads as a slip, and should probably be "searches for ``i`` or ``v``".
