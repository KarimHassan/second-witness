import numpy as np
import pytest
from numpy.polynomial.polynomial import Polynomial

from pvlib.bifacial.loss_models import power_mismatch_deline


@pytest.mark.parametrize(
    "rmad, expected",
    [
        (0.0, 0.0),      # 0.142*0 + 3.2*0**2 = 0
        (0.05, 0.0151),  # 0.142*0.05 + 3.2*0.0025 = 0.0071 + 0.0080
        (0.1, 0.0462),   # 0.142*0.1 + 3.2*0.01 = 0.0142 + 0.0320
        (0.2, 0.1564),   # 0.142*0.2 + 3.2*0.04 = 0.0284 + 0.1280
    ],
)
def test_default_model_scalar(rmad, expected):
    assert power_mismatch_deline(rmad) == pytest.approx(expected, abs=1e-12)


def test_default_model_matches_percent_form_of_equation_11():
    delta_percent = np.array([1.0, 5.0, 10.0, 25.0])
    # M[%] = 0.142*D + 0.032*D**2
    # D=1: 0.174; D=5: 1.51; D=10: 4.62; D=25: 23.55
    expected_percent = np.array([0.174, 1.51, 4.62, 23.55])
    result = power_mismatch_deline(delta_percent / 100)
    np.testing.assert_allclose(result * 100, expected_percent, rtol=1e-12)


def test_array_input_preserves_shape():
    rmad = np.array([[0.0, 0.05], [0.1, 0.2]])
    # same arithmetic as the scalar cases above
    expected = np.array([[0.0, 0.0151], [0.0462, 0.1564]])
    result = power_mismatch_deline(rmad)
    assert result.shape == (2, 2)
    np.testing.assert_allclose(result, expected, rtol=1e-12, atol=1e-12)


def test_rmad_computed_from_cell_irradiance():
    g = np.array([900.0, 1100.0])
    # sum_ij |Gi - Gj| = 200 + 200 = 400; n**2 * mean = 4 * 1000 = 4000
    rmad = np.abs(g[:, None] - g[None, :]).sum() / (g.size**2 * g.mean())
    assert rmad == pytest.approx(0.1)
    # 0.142*0.1 + 3.2*0.01 = 0.0462
    assert power_mismatch_deline(rmad) == pytest.approx(0.0462)


@pytest.mark.parametrize(
    "fill_factor, expected",
    [
        (0.79, 0.0462),                # 0.0462 * 0.79/0.79
        (0.72, 0.0462 * 0.72 / 0.79),  # Eq. (7): M0 * FF1/FF0
        (0.83, 0.0462 * 0.83 / 0.79),  # Eq. (7): M0 * FF1/FF0
    ],
)
def test_fill_factor_scaling_with_default_reference(fill_factor, expected):
    result = power_mismatch_deline(0.1, fill_factor=fill_factor)
    assert result == pytest.approx(expected, rel=1e-12)


def test_fill_factor_with_custom_reference():
    result = power_mismatch_deline(0.1, fill_factor=0.80,
                                   fill_factor_reference=0.75)
    # 0.0462 * 0.80/0.75 = 0.04928
    assert result == pytest.approx(0.04928, rel=1e-12)


def test_fill_factor_equal_to_custom_reference_gives_no_scaling():
    result = power_mismatch_deline(0.1, fill_factor=0.7,
                                   fill_factor_reference=0.7)
    # 0.0462 * 0.7/0.7 = 0.0462
    assert result == pytest.approx(0.0462, rel=1e-12)


def test_custom_coefficients_are_in_ascending_order():
    result = power_mismatch_deline(0.1, coefficients=[0.01, 0.2, 1.0, 2.0])
    # 0.01 + 0.2*0.1 + 1.0*0.01 + 2.0*0.001 = 0.042
    assert result == pytest.approx(0.042, rel=1e-12)


def test_polynomial_object_matches_coefficients():
    result = power_mismatch_deline(0.1, coefficients=Polynomial([0.01, 0.2, 1]))
    # 0.01 + 0.02 + 0.01 = 0.04
    assert result == pytest.approx(0.04, rel=1e-12)


def test_polynomial_object_is_evaluated_as_is():
    poly = Polynomial([0.5, 0.1], domain=[0, 1], window=[-1, 1])
    result = power_mismatch_deline(0.25, coefficients=poly)
    # x=0.25 maps to 2*0.25 - 1 = -0.5; 0.5 + 0.1*(-0.5) = 0.45
    assert result == pytest.approx(0.45, rel=1e-12)


def test_fill_factor_applies_to_custom_coefficients():
    result = power_mismatch_deline(0.1, coefficients=[0.0, 0.5],
                                   fill_factor=0.6, fill_factor_reference=0.8)
    # (0.5*0.1) * 0.6/0.8 = 0.05 * 0.75 = 0.0375
    assert result == pytest.approx(0.0375, rel=1e-12)


# NOT SETTLED: fill_factor omitted with a non-default fill_factor_reference could mean no correction (FF1 = FF0) or FF1 = 0.79 scaled by 0.79/FF0; which is intended?
