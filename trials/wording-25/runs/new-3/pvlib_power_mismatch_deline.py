import numpy as np
import pytest
from numpy.polynomial.polynomial import Polynomial

from pvlib.bifacial.loss_models import power_mismatch_deline


def test_zero_rmad_gives_zero_loss():
    # 0.142*0 + 3.2*0**2 = 0
    assert power_mismatch_deline(0.0) == pytest.approx(0.0, abs=1e-15)


@pytest.mark.parametrize("rmad, expected", [
    (0.01, 0.00174),  # 0.142*0.01 + 3.2*0.0001 = 0.00142 + 0.00032
    (0.05, 0.0151),   # 0.142*0.05 + 3.2*0.0025 = 0.0071 + 0.008
    (0.10, 0.0462),   # 0.142*0.10 + 3.2*0.01 = 0.0142 + 0.032
    (0.20, 0.1564),   # 0.142*0.20 + 3.2*0.04 = 0.0284 + 0.128
])
def test_default_polynomial_scalar(rmad, expected):
    assert power_mismatch_deline(rmad) == pytest.approx(expected, rel=1e-12)


def test_default_matches_percent_form_of_equation_11():
    # Delta = 10 %: M = 0.142*10 + 0.032*10**2 = 1.42 + 3.2 = 4.62 % = 0.0462
    assert 100 * power_mismatch_deline(0.10) == pytest.approx(4.62, rel=1e-12)


def test_array_input_is_evaluated_elementwise():
    rmad = np.array([0.0, 0.05, 0.10, 0.20])
    # values as derived from 0.142*d + 3.2*d**2
    expected = np.array([0.0, 0.0151, 0.0462, 0.1564])
    result = power_mismatch_deline(rmad)
    assert result.shape == rmad.shape
    np.testing.assert_allclose(result, expected, rtol=1e-12, atol=1e-15)


def test_rmad_computed_from_cell_irradiances():
    g = np.array([900.0, 1100.0])
    # sum |gi - gj| = 0 + 200 + 200 + 0 = 400; n**2 * mean = 4 * 1000 = 4000
    # rmad = 0.1; loss = 0.0142 + 0.032 = 0.0462
    rmad = np.abs(g[:, None] - g[None, :]).sum() / (g.size**2 * g.mean())
    assert power_mismatch_deline(rmad) == pytest.approx(0.0462, rel=1e-12)


def test_lower_fill_factor_scales_loss_down():
    # 0.0462 * 0.70 / 0.79
    result = power_mismatch_deline(0.10, fill_factor=0.70)
    assert result == pytest.approx(0.0462 * 0.70 / 0.79, rel=1e-12)


def test_higher_fill_factor_scales_loss_up():
    # 0.0462 * 0.82 / 0.79
    result = power_mismatch_deline(0.10, fill_factor=0.82)
    assert result == pytest.approx(0.0462 * 0.82 / 0.79, rel=1e-12)


def test_fill_factor_equal_to_default_reference_leaves_loss_unchanged():
    # 0.0462 * 0.79 / 0.79 = 0.0462
    result = power_mismatch_deline(0.10, fill_factor=0.79)
    assert result == pytest.approx(0.0462, rel=1e-12)


def test_custom_fill_factor_reference():
    # 0.0462 * 0.72 / 0.80 = 0.0462 * 0.9 = 0.04158
    result = power_mismatch_deline(
        0.10, fill_factor=0.72, fill_factor_reference=0.80)
    assert result == pytest.approx(0.04158, rel=1e-12)


def test_custom_coefficients_lowest_order_first():
    # 0.01 + 0.2*0.1 + 1.0*0.01 = 0.04
    result = power_mismatch_deline(0.10, coefficients=(0.01, 0.2, 1.0))
    assert result == pytest.approx(0.04, rel=1e-12)


def test_custom_cubic_coefficients():
    # 0 + 0.1*0.2 + 0.5*0.04 + 2*0.008 = 0.02 + 0.02 + 0.016 = 0.056
    result = power_mismatch_deline(0.20, coefficients=[0, 0.1, 0.5, 2.0])
    assert result == pytest.approx(0.056, rel=1e-12)


def test_polynomial_object():
    # 0.01 + 0.2*0.1 + 1.0*0.01 = 0.04
    result = power_mismatch_deline(
        0.10, coefficients=Polynomial([0.01, 0.2, 1.0]))
    assert result == pytest.approx(0.04, rel=1e-12)


def test_polynomial_object_domain_is_respected():
    poly = Polynomial([1.0, 2.0], domain=[0, 2], window=[-1, 1])
    # mapped t = x - 1 = 0.5 at x = 1.5 (arbitrary input to check evaluation)
    # 1 + 2*0.5 = 2
    result = power_mismatch_deline(1.5, coefficients=poly)
    assert result == pytest.approx(2.0, rel=1e-12)


def test_fill_factor_applies_to_custom_coefficients():
    # (0.2*0.1) * 0.60 / 0.80 = 0.02 * 0.75 = 0.015
    result = power_mismatch_deline(
        0.10, coefficients=(0, 0.2), fill_factor=0.60,
        fill_factor_reference=0.80)
    assert result == pytest.approx(0.015, rel=1e-12)


# NOT SETTLED: fill_factor omitted with a non-default fill_factor_reference could mean no correction or a module fill factor of 0.79; which is intended?
# WORDING: "The losses definition is Eq. (1)", should be "The loss definition is Eq. (1)".
# WORDING: "equation (11) [1]_", should be "equation (11) of [1]_".
