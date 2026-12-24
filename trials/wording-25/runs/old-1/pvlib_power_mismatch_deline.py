import numpy as np
import pytest
from numpy.polynomial import Polynomial

from pvlib.bifacial.loss_models import power_mismatch_deline


@pytest.mark.parametrize(
    "rmad, expected",
    [
        # 0.142*0.01 + 3.2*0.01**2 = 0.00142 + 0.00032
        (0.01, 0.00174),
        # 0.142*0.05 + 3.2*0.05**2 = 0.0071 + 0.008
        (0.05, 0.0151),
        # 0.142*0.1 + 3.2*0.1**2 = 0.0142 + 0.032
        (0.1, 0.0462),
        # 0.142*0.2 + 3.2*0.2**2 = 0.0284 + 0.128
        (0.2, 0.1564),
    ],
)
def test_default_model_scalar(rmad, expected):
    assert power_mismatch_deline(rmad) == pytest.approx(expected, rel=1e-10)


def test_zero_rmad_gives_zero_loss():
    # 0.142*0 + 3.2*0**2 = 0
    assert power_mismatch_deline(0.0) == pytest.approx(0.0, abs=1e-15)


def test_default_model_matches_percent_form_of_equation_11():
    rmad_percent = 15.0
    # M[%] = 0.142*15 + 0.032*15**2 = 2.13 + 7.2 = 9.33 %
    expected = 9.33 / 100
    result = power_mismatch_deline(rmad_percent / 100)
    assert result == pytest.approx(expected, rel=1e-10)


def test_array_input_is_evaluated_elementwise():
    rmad = np.array([0.0, 0.05, 0.1, 0.2])
    # 0; 0.0071+0.008; 0.0142+0.032; 0.0284+0.128
    expected = np.array([0.0, 0.0151, 0.0462, 0.1564])
    result = power_mismatch_deline(rmad)
    assert np.shape(result) == (4,)
    np.testing.assert_allclose(result, expected, rtol=1e-10, atol=1e-15)


def test_rmad_computed_from_cell_irradiances():
    g = np.array([800.0, 1000.0])
    # sum |Gi-Gj| = 200 + 200 = 400; n**2 * mean = 4 * 900 = 3600
    rmad = np.abs(g[:, None] - g[None, :]).sum() / (g.size**2 * g.mean())
    # RMAD = 1/9; M = 0.142/9 + 3.2/81
    expected = 0.142 / 9 + 3.2 / 81
    assert power_mismatch_deline(rmad) == pytest.approx(expected, rel=1e-10)


@pytest.mark.parametrize(
    "fill_factor, expected",
    [
        # 0.0462 * 0.70 / 0.79
        (0.70, 0.0462 * 0.70 / 0.79),
        # 0.0462 * 0.83 / 0.79
        (0.83, 0.0462 * 0.83 / 0.79),
        # 0.0462 * 0.79 / 0.79
        (0.79, 0.0462),
    ],
)
def test_fill_factor_scales_loss(fill_factor, expected):
    result = power_mismatch_deline(0.1, fill_factor=fill_factor)
    assert result == pytest.approx(expected, rel=1e-10)


def test_custom_fill_factor_reference():
    # 0.0462 * 0.72 / 0.80 = 0.04158
    result = power_mismatch_deline(0.1, fill_factor=0.72,
                                   fill_factor_reference=0.80)
    assert result == pytest.approx(0.04158, rel=1e-10)


def test_custom_coefficients_are_in_ascending_order():
    # 0.01 + 0.2*0.1 + 1.5*0.1**2 = 0.01 + 0.02 + 0.015
    result = power_mismatch_deline(0.1, coefficients=[0.01, 0.2, 1.5])
    assert result == pytest.approx(0.045, rel=1e-10)


def test_custom_cubic_coefficients():
    # 0 + 0.1*0.2 + 1*0.2**2 + 2*0.2**3 = 0.02 + 0.04 + 0.016
    result = power_mismatch_deline(0.2, coefficients=(0, 0.1, 1.0, 2.0))
    assert result == pytest.approx(0.076, rel=1e-10)


def test_polynomial_object():
    poly = Polynomial([0.01, 0.2, 1.5])
    # 0.01 + 0.2*0.1 + 1.5*0.1**2 = 0.045
    result = power_mismatch_deline(0.1, coefficients=poly)
    assert result == pytest.approx(0.045, rel=1e-10)


def test_polynomial_object_is_evaluated_as_is():
    poly = Polynomial([0, 0.2], domain=[0, 1], window=[0, 2])
    # domain maps x=0.1 to 0.2; 0.2 * 0.2 = 0.04
    result = power_mismatch_deline(0.1, coefficients=poly)
    assert result == pytest.approx(0.04, rel=1e-10)


def test_fill_factor_applies_to_custom_coefficients():
    # (0.2*0.1) * 0.60 / 0.80 = 0.02 * 0.75 = 0.015
    result = power_mismatch_deline(0.1, coefficients=(0, 0.2),
                                   fill_factor=0.60,
                                   fill_factor_reference=0.80)
    assert result == pytest.approx(0.015, rel=1e-10)


# NOT SETTLED: with fill_factor omitted and fill_factor_reference not 0.79, the text "the default fill_factor_reference of 0.79 is used" can mean no correction or FF1 = 0.79; should the loss be left unscaled or multiplied by 0.79/FF0?
