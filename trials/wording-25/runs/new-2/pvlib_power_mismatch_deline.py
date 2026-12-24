import numpy as np
import pytest
from numpy.polynomial import Polynomial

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
    # 0.142*rmad + 3.2*rmad**2, as worked out element by element:
    # 0, 0.0071+0.008, 0.0142+0.032, 0.0284+0.128
    expected = np.array([0.0, 0.0151, 0.0462, 0.1564])
    result = power_mismatch_deline(rmad)
    assert result.shape == rmad.shape
    np.testing.assert_allclose(result, expected, rtol=0, atol=1e-12)


def test_matches_percentage_form_of_equation_11():
    # Delta = 10 %: M[%] = 0.142*10 + 0.032*10**2 = 1.42 + 3.2 = 4.62 %
    assert 100 * power_mismatch_deline(0.10) == pytest.approx(4.62)


def test_rmad_from_cell_irradiances():
    g = np.array([900.0, 1000.0, 1100.0])
    # sum |Gi - Gj| = 2*(100 + 200 + 100) = 800
    # n**2 * mean = 9 * 1000 = 9000, so rmad = 800/9000 = 4/45
    rmad = np.abs(g[:, None] - g[None, :]).sum() / (g.size**2 * g.mean())
    # 0.142*4/45 + 3.2*16/2025 = 0.012622222222 + 0.025283950617
    assert power_mismatch_deline(rmad) == pytest.approx(0.037906172839)


def test_fill_factor_scales_loss():
    # 0.0462 * 0.70 / 0.79
    expected = 0.0462 * 0.70 / 0.79
    result = power_mismatch_deline(0.1, fill_factor=0.70)
    assert result == pytest.approx(expected)


def test_fill_factor_equal_to_reference_is_unchanged():
    # 0.0462 * 0.79 / 0.79 = 0.0462
    result = power_mismatch_deline(0.1, fill_factor=0.79)
    assert result == pytest.approx(0.0462)


def test_custom_fill_factor_reference():
    # 0.0462 * 0.60 / 0.80 = 0.03465
    result = power_mismatch_deline(0.1, fill_factor=0.60,
                                   fill_factor_reference=0.80)
    assert result == pytest.approx(0.03465)


def test_fill_factor_with_array():
    # half the reference fill factor halves the loss:
    # 0.0462/2 = 0.0231, 0.1564/2 = 0.0782
    result = power_mismatch_deline(np.array([0.1, 0.2]), fill_factor=0.395)
    np.testing.assert_allclose(result, [0.0231, 0.0782])


def test_custom_coefficients_ascending_order():
    # 0.01 + 0.5*0.1 + 2.0*0.1**2 = 0.01 + 0.05 + 0.02 = 0.08
    result = power_mismatch_deline(0.1, coefficients=(0.01, 0.5, 2.0))
    assert result == pytest.approx(0.08)


def test_higher_order_coefficients():
    # 10 * 0.2**3 = 0.08
    result = power_mismatch_deline(0.2, coefficients=[0, 0, 0, 10])
    assert result == pytest.approx(0.08)


def test_polynomial_object():
    # 0.01 + 0.5*0.1 = 0.06
    result = power_mismatch_deline(0.1, coefficients=Polynomial([0.01, 0.5]))
    assert result == pytest.approx(0.06)


def test_polynomial_object_evaluated_as_is():
    # domain [0, 1] maps to window [-1, 1]: u = 2*0.75 - 1 = 0.5; p(u) = u
    poly = Polynomial([0, 1], domain=[0, 1], window=[-1, 1])
    result = power_mismatch_deline(0.75, coefficients=poly)
    assert result == pytest.approx(0.5)


def test_fill_factor_applies_to_custom_polynomial():
    # (0.01 + 0.5*0.1) * 0.60/0.80 = 0.06 * 0.75 = 0.045
    result = power_mismatch_deline(0.1, coefficients=Polynomial([0.01, 0.5]),
                                   fill_factor=0.60,
                                   fill_factor_reference=0.80)
    assert result == pytest.approx(0.045)


# NOT SETTLED: with `fill_factor` omitted but `fill_factor_reference` changed from 0.79, the text can mean no correction or FF1 = 0.79; which is intended?

# WORDING: "The losses definition is Eq. (1)", correction: "The loss definition is Eq. (1)".
