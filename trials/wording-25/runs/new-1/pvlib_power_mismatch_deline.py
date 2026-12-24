import numpy as np
import pytest

from pvlib.bifacial.loss_models import power_mismatch_deline


@pytest.mark.parametrize("rmad, expected", [
    (0.0, 0.0),      # 0.142*0 + 3.2*0**2 = 0
    (0.05, 0.0151),  # 0.142*0.05 + 3.2*0.0025 = 0.0071 + 0.008
    (0.1, 0.0462),   # 0.142*0.1 + 3.2*0.01 = 0.0142 + 0.032
    (0.2, 0.1564),   # 0.142*0.2 + 3.2*0.04 = 0.0284 + 0.128
])
def test_default_model_scalar(rmad, expected):
    assert power_mismatch_deline(rmad) == pytest.approx(expected, abs=1e-12)


def test_default_model_array():
    rmad = np.array([0.0, 0.05, 0.1, 0.2])
    # same arithmetic as the scalar cases above
    expected = np.array([0.0, 0.0151, 0.0462, 0.1564])
    result = power_mismatch_deline(rmad)
    assert result.shape == rmad.shape
    np.testing.assert_allclose(result, expected, rtol=0, atol=1e-12)


def test_default_model_matches_percent_form_of_equation_11():
    delta_percent = np.array([1.0, 5.0, 10.0, 25.0])
    # M[%] = 0.142*D + 0.032*D**2
    # D=1:  0.142 + 0.032 = 0.174
    # D=5:  0.71 + 0.8 = 1.51
    # D=10: 1.42 + 3.2 = 4.62
    # D=25: 3.55 + 20.0 = 23.55
    expected_percent = np.array([0.174, 1.51, 4.62, 23.55])
    result = power_mismatch_deline(delta_percent / 100)
    np.testing.assert_allclose(result * 100, expected_percent, rtol=1e-12)


@pytest.mark.parametrize("fill_factor, expected", [
    (0.79, 0.0462),               # 0.0462 * 0.79/0.79
    (0.70, 0.0462 * 0.70 / 0.79),  # lower FF scales the loss down
    (0.82, 0.0462 * 0.82 / 0.79),  # higher FF scales the loss up
])
def test_fill_factor_correction_equation_7(fill_factor, expected):
    result = power_mismatch_deline(0.1, fill_factor=fill_factor)
    assert result == pytest.approx(expected, rel=1e-12)


def test_custom_fill_factor_reference():
    # 0.0462 * 0.80/0.75 = 0.04928
    result = power_mismatch_deline(0.1, fill_factor=0.80,
                                   fill_factor_reference=0.75)
    assert result == pytest.approx(0.04928, rel=1e-12)


def test_fill_factor_correction_array():
    rmad = np.array([0.05, 0.2])
    # [0.0151, 0.1564] * 0.70/0.80 = [0.0132125, 0.13685]
    result = power_mismatch_deline(rmad, fill_factor=0.70,
                                   fill_factor_reference=0.80)
    np.testing.assert_allclose(result, [0.0132125, 0.13685], rtol=1e-12)


@pytest.mark.parametrize("coefficients", [
    (0.01, 0.2, 0.5),
    [0.01, 0.2, 0.5],
    np.array([0.01, 0.2, 0.5]),
])
def test_custom_coefficients_lowest_order_first(coefficients):
    # 0.01 + 0.2*0.1 + 0.5*0.01 = 0.01 + 0.02 + 0.005 = 0.035
    result = power_mismatch_deline(0.1, coefficients=coefficients)
    assert result == pytest.approx(0.035, rel=1e-12)


def test_custom_cubic_coefficients():
    # 0 + 0.1*0.2 + 0.2*0.04 + 0.3*0.008 = 0.02 + 0.008 + 0.0024 = 0.0304
    result = power_mismatch_deline(0.2, coefficients=(0, 0.1, 0.2, 0.3))
    assert result == pytest.approx(0.0304, rel=1e-12)


def test_polynomial_object():
    poly = np.polynomial.Polynomial([0.01, 0.2, 0.5])
    # 0.01 + 0.02 + 0.005 = 0.035
    result = power_mismatch_deline(0.1, coefficients=poly)
    assert result == pytest.approx(0.035, rel=1e-12)


def test_polynomial_object_evaluated_as_is():
    poly = np.polynomial.Polynomial([0.5, 0.25], domain=[0, 1],
                                    window=[-1, 1])
    # domain maps x=0.1 to 2*0.1 - 1 = -0.8; 0.5 + 0.25*(-0.8) = 0.3
    result = power_mismatch_deline(0.1, coefficients=poly)
    assert result == pytest.approx(0.3, rel=1e-12)


def test_polynomial_object_with_fill_factor():
    poly = np.polynomial.Polynomial([0.01, 0.2, 0.5])
    # 0.035 * 0.60/0.80 = 0.02625
    result = power_mismatch_deline(0.1, coefficients=poly, fill_factor=0.60,
                                   fill_factor_reference=0.80)
    assert result == pytest.approx(0.02625, rel=1e-12)


# NOT SETTLED: fill_factor omitted with a non-default fill_factor_reference; should no correction apply, or should fill_factor be taken as 0.79 and scaled by 0.79/fill_factor_reference?

# WORDING: "The losses definition is Eq. (1)", and it should read "The loss definition is Eq. (1)".
