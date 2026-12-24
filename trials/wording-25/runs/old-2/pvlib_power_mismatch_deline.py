import numpy as np
import pytest
from numpy.polynomial import Polynomial

from pvlib.bifacial.loss_models import power_mismatch_deline


def test_default_model_scalar():
    # 0.142*0.1 + 0.032*100*0.1**2 = 0.0142 + 0.032 = 0.0462
    assert power_mismatch_deline(0.1) == pytest.approx(0.0462)


def test_default_model_matches_percentage_form():
    # Delta = 20 %: M = 0.142*20 + 0.032*20**2 = 2.84 + 12.8 = 15.64 % = 0.1564
    assert power_mismatch_deline(0.2) == pytest.approx(0.1564)


def test_zero_rmad_gives_zero_loss():
    # 0.142*0 + 3.2*0**2 = 0
    assert power_mismatch_deline(0.0) == pytest.approx(0.0)


def test_default_model_array():
    rmad = np.array([0.0, 0.05, 0.1, 0.2])
    # 0
    # 0.142*0.05 + 3.2*0.0025 = 0.0071 + 0.008 = 0.0151
    # 0.0142 + 0.032 = 0.0462
    # 0.0284 + 0.128 = 0.1564
    expected = np.array([0.0, 0.0151, 0.0462, 0.1564])
    result = power_mismatch_deline(rmad)
    assert result.shape == rmad.shape
    np.testing.assert_allclose(result, expected, atol=1e-12)


def test_rmad_computed_from_cell_irradiances():
    g = np.array([900.0, 1100.0])
    # sum|Gi - Gj| = 200 + 200 = 400; n**2 * mean = 4 * 1000 = 4000; RMAD = 0.1
    rmad = np.abs(g[:, None] - g[None, :]).sum() / (g.size**2 * g.mean())
    # 0.142*0.1 + 3.2*0.01 = 0.0462
    assert power_mismatch_deline(rmad) == pytest.approx(0.0462)


def test_fill_factor_scales_loss():
    # 0.0462 * 0.72 / 0.79
    expected = 0.0462 * 0.72 / 0.79
    result = power_mismatch_deline(0.1, fill_factor=0.72)
    assert result == pytest.approx(expected)


def test_fill_factor_equal_to_reference_is_unchanged():
    # 0.0462 * 0.79 / 0.79 = 0.0462
    result = power_mismatch_deline(0.1, fill_factor=0.79)
    assert result == pytest.approx(0.0462)


def test_custom_fill_factor_reference():
    # 0.0462 * 0.6 / 0.8 = 0.03465
    result = power_mismatch_deline(0.1, fill_factor=0.6,
                                   fill_factor_reference=0.8)
    assert result == pytest.approx(0.03465)


def test_reference_without_fill_factor_does_not_scale():
    # no module fill factor given, so no correction: 0.0462
    result = power_mismatch_deline(0.1, fill_factor_reference=0.7)
    assert result == pytest.approx(0.0462)


def test_custom_coefficients_constant_term_first():
    # 0.01 + 0.2*0.1 + 0.5*0.1**2 + 2*0.1**3
    # = 0.01 + 0.02 + 0.005 + 0.002 = 0.037
    result = power_mismatch_deline(0.1, coefficients=[0.01, 0.2, 0.5, 2.0])
    assert result == pytest.approx(0.037)


def test_polynomial_object():
    # 0.02 + 0.3*0.1 = 0.05
    result = power_mismatch_deline(0.1, coefficients=Polynomial([0.02, 0.3]))
    assert result == pytest.approx(0.05)


def test_polynomial_with_domain_is_evaluated_as_is():
    poly = Polynomial([0.1, 0.05], domain=[0, 2], window=[-1, 1])
    # x = 0.5 maps to -0.5; 0.1 + 0.05*(-0.5) = 0.075
    result = power_mismatch_deline(0.5, coefficients=poly)
    assert result == pytest.approx(0.075)


def test_fill_factor_applies_to_custom_polynomial():
    # (0.02 + 0.3*0.1) * 0.6 / 0.8 = 0.05 * 0.75 = 0.0375
    result = power_mismatch_deline(0.1, coefficients=Polynomial([0.02, 0.3]),
                                   fill_factor=0.6, fill_factor_reference=0.8)
    assert result == pytest.approx(0.0375)
