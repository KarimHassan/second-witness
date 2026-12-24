# generated: haiku / doc-only / temperature.ross
import numpy as np
import pytest

from pvlib.temperature import ross


def test_k_form_matches_equation():
    # T_C = T_a + k * S = 25 + 0.02 * 1000 = 25 + 20 = 45
    assert ross(1000, 25, k=0.02) == pytest.approx(45.0, rel=1e-12)


def test_noct_form_at_noct_conditions():
    # k = (NOCT - 20) / 800 = (45 - 20) / 800 = 0.03125
    # T_C = 20 + 0.03125 * 800 = 20 + 25 = 45
    assert ross(800, 20, noct=45) == pytest.approx(45.0, rel=1e-12)


def test_noct_form_general_case():
    # k = (60 - 20) / 800 = 0.05
    # T_C = 10 + 0.05 * 1000 = 10 + 50 = 60
    assert ross(1000, 10, noct=60) == pytest.approx(60.0, rel=1e-12)


def test_zero_irradiance_returns_ambient():
    # T_C = 17.5 + 0.03 * 0 = 17.5
    assert ross(0, 17.5, k=0.03) == pytest.approx(17.5, rel=1e-12)


def test_noct_and_equivalent_k_agree():
    # k = (50 - 20) / 800 = 0.0375
    # T_C = 12 + 0.0375 * 650 = 12 + 24.375 = 36.375
    noct_result = ross(650, 12, noct=50)
    k_result = ross(650, 12, k=0.0375)
    assert noct_result == pytest.approx(36.375, rel=1e-12)
    assert k_result == pytest.approx(36.375, rel=1e-12)


def test_temperature_rise_is_linear_in_irradiance():
    # rise = k * S; k = 0.02
    # S = 400: rise = 0.02 * 400 = 8   -> T = 20 + 8 = 28
    # S = 800: rise = 0.02 * 800 = 16  -> T = 20 + 16 = 36
    rise_400 = ross(400, 20, k=0.02) - 20
    rise_800 = ross(800, 20, k=0.02) - 20
    assert rise_400 == pytest.approx(8.0, rel=1e-12)
    assert rise_800 == pytest.approx(16.0, rel=1e-12)
    assert rise_800 == pytest.approx(2 * rise_400, rel=1e-12)


def test_free_standing_table_value():
    # k = 0.0208 (table entry)
    # T_C = 30 + 0.0208 * 1000 = 30 + 20.8 = 50.8
    assert ross(1000, 30, k=0.0208) == pytest.approx(50.8, rel=1e-12)


def test_negative_ambient_temperature():
    # T_C = -5 + 0.04 * 500 = -5 + 20 = 15
    assert ross(500, -5, k=0.04) == pytest.approx(15.0, rel=1e-12)


def test_array_inputs_are_elementwise():
    # k = (45 - 20) / 800 = 0.03125
    # S = 0:    T = 20 + 0 = 20
    # S = 800:  T = 20 + 0.03125 * 800 = 20 + 25 = 45
    # S = 1000: T = 10 + 0.03125 * 1000 = 10 + 31.25 = 41.25
    poa = np.array([0.0, 800.0, 1000.0])
    ta = np.array([20.0, 20.0, 10.0])
    expected = np.array([20.0, 45.0, 41.25])
    result = np.asarray(ross(poa, ta, noct=45))
    np.testing.assert_allclose(result, expected, rtol=1e-12)
