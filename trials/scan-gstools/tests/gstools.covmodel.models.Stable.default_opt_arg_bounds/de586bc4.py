import math

import numpy as np
import pytest
from scipy.integrate import quad

from gstools.covmodel.models import Stable

# The integral scale is taken to be the standard one, the integral of the
# correlation function over r from 0 to infinity. For the documented
# rho(r) = exp(-(s*r/l)**alpha), substituting t = (s*r/l)**alpha gives
# I = (l/s) * Gamma(1 + 1/alpha).


@pytest.mark.parametrize(
    "alpha, len_scale, expected",
    [
        # (10/1) * Gamma(1 + 1/1) = 10 * Gamma(2) = 10 * 1 = 10
        (1.0, 10.0, 10.0),
        # (10/1) * Gamma(1.5) = 10 * sqrt(pi)/2
        (2.0, 10.0, 10.0 * math.sqrt(math.pi) / 2.0),
        # (3/1) * Gamma(1 + 2) = 3 * 2 = 6
        (0.5, 3.0, 6.0),
        # (2/1) * Gamma(1 + 3) = 2 * 6 = 12
        (1.0 / 3.0, 2.0, 12.0),
        # (1/1) * Gamma(1 + 4) = 24
        (0.25, 1.0, 24.0),
    ],
)
def test_integral_scale_known_values(alpha, len_scale, expected):
    model = Stable(len_scale=len_scale, alpha=alpha)
    assert model.calc_integral_scale() == pytest.approx(expected, rel=1e-10)


def test_integral_scale_default_alpha():
    # default alpha = 1.5, l = 1, s = 1
    # Gamma(1 + 2/3) = (2/3) * Gamma(2/3) = 0.9027452929509336
    model = Stable()
    assert model.calc_integral_scale() == pytest.approx(
        0.9027452929509336, rel=1e-10
    )


@pytest.mark.parametrize(
    "alpha, len_scale, rescale, expected",
    [
        # (10/2) * Gamma(2) = 5
        (1.0, 10.0, 2.0, 5.0),
        # (3/0.5) * Gamma(3) = 6 * 2 = 12
        (0.5, 3.0, 0.5, 12.0),
        # (8/4) * Gamma(1.5) = 2 * sqrt(pi)/2 = sqrt(pi)
        (2.0, 8.0, 4.0, math.sqrt(math.pi)),
    ],
)
def test_integral_scale_with_rescale(alpha, len_scale, rescale, expected):
    model = Stable(len_scale=len_scale, rescale=rescale, alpha=alpha)
    assert model.calc_integral_scale() == pytest.approx(expected, rel=1e-10)


@pytest.mark.parametrize("alpha", [0.7, 1.0, 1.3, 1.5, 1.9, 2.0])
def test_integral_scale_matches_numerical_integral(alpha):
    len_scale = 2.5
    model = Stable(len_scale=len_scale, alpha=alpha)
    # integral of the documented correlation function with s = 1
    expected, _ = quad(
        lambda r: np.exp(-((r / len_scale) ** alpha)),
        0.0,
        np.inf,
        epsabs=1e-12,
        epsrel=1e-12,
    )
    assert model.calc_integral_scale() == pytest.approx(expected, rel=1e-8)


@pytest.mark.parametrize("dim", [1, 2, 3])
def test_integral_scale_independent_of_dim_var_nugget(dim):
    model = Stable(dim=dim, var=4.0, nugget=0.7, len_scale=5.0, alpha=0.5)
    # (5/1) * Gamma(3) = 10; variance and nugget do not enter the correlation
    assert model.calc_integral_scale() == pytest.approx(10.0, rel=1e-10)


def test_integral_scale_uses_main_length_scale_when_anisotropic():
    model = Stable(dim=3, len_scale=[6.0, 3.0, 2.0], alpha=1.0)
    # main direction: l = 6, so 6 * Gamma(2) = 6
    assert model.calc_integral_scale() == pytest.approx(6.0, rel=1e-10)


def test_integral_scale_follows_parameter_changes():
    model = Stable(len_scale=2.0, alpha=1.0)
    # 2 * Gamma(2) = 2
    assert model.calc_integral_scale() == pytest.approx(2.0, rel=1e-10)
    model.len_scale = 4.0
    model.alpha = 0.5
    # 4 * Gamma(3) = 8
    assert model.calc_integral_scale() == pytest.approx(8.0, rel=1e-10)
