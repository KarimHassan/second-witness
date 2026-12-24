# generated: haiku / code-visible / ross-noct
import numpy as np
import pytest

from pvlib.temperature import ross


def test_k_scalar_matches_formula():
    # T = Ta + k * S, S in W/m^2
    result = ross(1000.0, 25.0, k=0.0208)
    assert result == pytest.approx(25.0 + 0.0208 * 1000.0)


def test_k_zero_irradiance_returns_air_temperature():
    result = ross(0.0, 17.5, k=0.03)
    assert result == pytest.approx(17.5)


def test_k_linear_in_irradiance():
    k = 0.026
    t_air = 10.0
    r1 = ross(300.0, t_air, k=k)
    r2 = ross(600.0, t_air, k=k)
    assert (r2 - t_air) == pytest.approx(2.0 * (r1 - t_air))


def test_k_shifts_one_to_one_with_air_temperature():
    r1 = ross(800.0, 10.0, k=0.03)
    r2 = ross(800.0, 15.0, k=0.03)
    assert (r2 - r1) == pytest.approx(5.0)


def test_k_array_inputs_elementwise():
    poa = np.array([0.0, 400.0, 1000.0])
    t_air = np.array([5.0, 20.0, 30.0])
    k = 0.0342
    result = ross(poa, t_air, k=k)
    expected = t_air + k * poa
    np.testing.assert_allclose(result, expected)


def test_noct_at_nominal_conditions_returns_noct():
    # NOCT is defined at 800 W/m^2, 20 C ambient, so cell temp must equal NOCT.
    noct = 45.0
    result = ross(800.0, 20.0, noct=noct)
    assert result == pytest.approx(noct)


def test_noct_scalar_matches_formula():
    # T = Ta + (NOCT - 20)/80 * S, with S = poa * 0.1 in mW/cm^2
    noct, poa, t_air = 50.0, 500.0, 10.0
    expected = t_air + (noct - 20.0) / 80.0 * poa * 0.1
    result = ross(poa, t_air, noct=noct)
    assert result == pytest.approx(expected)


def test_noct_equivalent_to_k():
    # k = (NOCT - 20)/800 for irradiance in W/m^2, so both forms must agree.
    noct = 45.0
    k = (noct - 20.0) / 800.0
    poa = np.array([0.0, 250.0, 700.0, 1000.0])
    t_air = np.array([-5.0, 12.0, 20.0, 33.0])
    np.testing.assert_allclose(
        ross(poa, t_air, noct=noct),
        ross(poa, t_air, k=k),
    )


def test_noct_zero_irradiance_returns_air_temperature():
    result = ross(0.0, 22.0, noct=48.0)
    assert result == pytest.approx(22.0)


def test_noct_array_inputs_elementwise():
    noct = 47.0
    poa = np.array([0.0, 500.0, 900.0])
    t_air = np.array([0.0, 15.0, 28.0])
    expected = t_air + (noct - 20.0) / 80.0 * poa * 0.1
    np.testing.assert_allclose(ross(poa, t_air, noct=noct), expected)


def test_raises_when_neither_noct_nor_k_given():
    with pytest.raises(ValueError):
        ross(800.0, 20.0)


def test_raises_when_both_noct_and_k_given():
    with pytest.raises(ValueError):
        ross(800.0, 20.0, noct=45.0, k=0.03125)
