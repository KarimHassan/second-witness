# generated: haiku / undocumented / ross-noct
import numpy as np
import pytest

from pvlib.temperature import ross

# Reference model (NOCT, Ross-style linear model):
#   T_cell = T_air + (NOCT - 20) / 800 * G,  G in W/m^2
# Equivalently (NOCT - 20) / 80 * G[mW/cm^2] with G[mW/cm^2] = G[W/m^2] / 10.
# The k form is T_cell = T_air + k * G with k = (NOCT - 20) / 800.
# NOCT is defined as T_cell at G = 800 W/m^2, T_air = 20 C.


def _reference_noct(g, ta, noct):
    return ta + (noct - 20.0) / 800.0 * g


def test_noct_equals_noct_at_reference_conditions():
    # Definition of NOCT: at 800 W/m^2 and 20 C ambient, cell temp equals NOCT.
    assert ross(800.0, 20.0, noct=45.0) == pytest.approx(45.0)


def test_noct_adds_25_k_at_800_wm2_with_25c_ambient():
    assert ross(800.0, 25.0, noct=45.0) == pytest.approx(50.0)


def test_noct_matches_reference_formula_scalar():
    g, ta, noct = 650.0, 12.0, 47.0
    assert ross(g, ta, noct=noct) == pytest.approx(_reference_noct(g, ta, noct))


def test_noct_matches_reference_formula_array():
    g = np.array([0.0, 200.0, 400.0, 800.0, 1000.0])
    ta = np.array([-5.0, 0.0, 10.0, 20.0, 35.0])
    noct = 45.0
    result = ross(g, ta, noct=noct)
    np.testing.assert_allclose(result, _reference_noct(g, ta, noct), rtol=1e-12)


def test_k_form_matches_reference_formula():
    g, ta = 900.0, 18.0
    noct = 44.0
    k = (noct - 20.0) / 800.0
    assert ross(g, ta, k=k) == pytest.approx(_reference_noct(g, ta, noct))


def test_k_form_at_reference_conditions_returns_noct():
    k = (45.0 - 20.0) / 800.0
    assert ross(800.0, 20.0, k=k) == pytest.approx(45.0)


def test_noct_and_k_forms_agree():
    g = np.array([100.0, 500.0, 800.0, 1000.0])
    ta = np.array([0.0, 10.0, 20.0, 30.0])
    noct = 46.0
    k = (noct - 20.0) / 800.0
    np.testing.assert_allclose(
        ross(g, ta, noct=noct), ross(g, ta, k=k), rtol=1e-12
    )


def test_zero_irradiance_returns_air_temperature_noct():
    ta = np.array([-10.0, 0.0, 15.0, 30.0])
    np.testing.assert_allclose(ross(0.0, ta, noct=45.0), ta, rtol=1e-12)


def test_zero_irradiance_returns_air_temperature_k():
    ta = np.array([-10.0, 0.0, 15.0, 30.0])
    np.testing.assert_allclose(ross(0.0, ta, k=0.03), ta, rtol=1e-12)


def test_noct_equal_to_20_gives_air_temperature():
    g = np.array([0.0, 400.0, 1000.0])
    ta = np.array([5.0, 15.0, 25.0])
    np.testing.assert_allclose(ross(g, ta, noct=20.0), ta, rtol=1e-12)


def test_rise_above_ambient_is_linear_in_irradiance():
    ta = 22.0
    g = 300.0
    rise1 = ross(g, ta, noct=45.0) - ta
    rise2 = ross(2.0 * g, ta, noct=45.0) - ta
    assert rise2 == pytest.approx(2.0 * rise1)


def test_rise_above_ambient_is_linear_in_irradiance_k():
    ta = 22.0
    g = 300.0
    k = 0.03
    rise1 = ross(g, ta, k=k) - ta
    rise2 = ross(3.0 * g, ta, k=k) - ta
    assert rise2 == pytest.approx(3.0 * rise1)


def test_cell_temperature_exceeds_ambient_when_noct_above_20_and_irradiance_positive():
    ta = np.array([0.0, 10.0, 25.0])
    g = np.array([100.0, 500.0, 1000.0])
    assert np.all(ross(g, ta, noct=45.0) > ta)


def test_raises_when_neither_noct_nor_k_given():
    with pytest.raises(ValueError):
        ross(800.0, 25.0)


def test_raises_when_both_noct_and_k_given():
    with pytest.raises(ValueError):
        ross(800.0, 25.0, noct=45.0, k=0.03125)
