# generated: haiku / undocumented / haaland-digits
# NOTE: The reference formula below is Haaland (1983): 1/sqrt(f) = -1.8*log10[(eD/3.7)**1.11 + 6.9/Re].
# The implementation under test uses 9.6/Re instead of 6.9/Re, so the reference-match tests are
# expected to fail against it. The Colebrook and monotonicity tests check physical behaviour independently.
import math

import numpy as np
import pytest

from fluids.friction import Haaland


RE_VALUES = [4e3, 1e4, 1e5, 1e6, 1e8]
ED_VALUES = [0.0, 1e-6, 1e-4, 1e-3, 1e-2, 5e-2]


def _haaland_reference(Re, eD):
    arg = (eD / 3.7) ** 1.11 + 6.9 / Re
    inv_sqrt_f = -1.8 * math.log10(arg)
    return 1.0 / inv_sqrt_f ** 2


def _colebrook_reference(Re, eD):
    # Solve 1/sqrt(f) = -2 log10(eD/3.7 + 2.51/(Re*sqrt(f))) by fixed-point iteration.
    x = 7.0  # x = 1/sqrt(f)
    for _ in range(500):
        x_new = -2.0 * math.log10(eD / 3.7 + 2.51 * x / Re)
        if abs(x_new - x) < 1e-14:
            x = x_new
            break
        x = x_new
    return 1.0 / x ** 2


@pytest.mark.parametrize("Re", RE_VALUES)
@pytest.mark.parametrize("eD", ED_VALUES)
def test_matches_haaland_reference_formula(Re, eD):
    assert Haaland(Re, eD) == pytest.approx(_haaland_reference(Re, eD), rel=1e-12)


@pytest.mark.parametrize("Re", RE_VALUES)
@pytest.mark.parametrize("eD", ED_VALUES)
def test_close_to_colebrook_in_turbulent_range(Re, eD):
    # Haaland is documented to agree with Colebrook to within about 2% over this range.
    f_haaland = Haaland(Re, eD)
    f_colebrook = _colebrook_reference(Re, eD)
    assert f_haaland == pytest.approx(f_colebrook, rel=0.02)


@pytest.mark.parametrize("Re", RE_VALUES)
def test_smooth_pipe_limit_matches_reference(Re):
    assert Haaland(Re, 0.0) == pytest.approx(_haaland_reference(Re, 0.0), rel=1e-12)


@pytest.mark.parametrize("Re", RE_VALUES)
def test_friction_factor_increases_with_relative_roughness(Re):
    values = [Haaland(Re, eD) for eD in sorted(ED_VALUES)]
    assert all(b >= a for a, b in zip(values, values[1:]))


@pytest.mark.parametrize("eD", ED_VALUES)
def test_friction_factor_decreases_with_reynolds_number(eD):
    Re_sorted = sorted(RE_VALUES)
    values = [Haaland(Re, eD) for Re in Re_sorted]
    assert all(b <= a for a, b in zip(values, values[1:]))


@pytest.mark.parametrize("Re", RE_VALUES)
@pytest.mark.parametrize("eD", ED_VALUES)
def test_friction_factor_is_positive_and_finite(Re, eD):
    f = Haaland(Re, eD)
    assert math.isfinite(f)
    assert f > 0.0


def test_returns_python_float_like_value():
    f = Haaland(1e5, 1e-4)
    assert np.isscalar(f) or isinstance(f, float)
    assert float(f) == pytest.approx(f)
