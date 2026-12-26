import numpy as np
import pytest

from gstools.covmodel.models import SuperSpherical

# h is the normalized distance s*r/l, so the documented function is
#   cor(h) = 1 - h*F(1/2,-nu;3/2;h^2)/F(1/2,-nu;3/2;1)  for h < 1, else 0
# and h*F(1/2,-nu;3/2;h^2) = integral_0^h (1-t^2)^nu dt


def _check(model, h, expected, tol=1e-10):
    np.testing.assert_allclose(model.cor(h), expected, rtol=0, atol=tol)


@pytest.mark.parametrize(
    "dim, nu", [(1, 0.0), (2, 0.5), (3, 1.0), (5, 2.0), (7, 3.0)]
)
def test_default_nu(dim, nu):
    # default nu = (dim-1)/2
    assert SuperSpherical(dim=dim).nu == pytest.approx(nu)


@pytest.mark.parametrize(
    "h, expected",
    [
        (0.25, 0.75),  # 1 - 0.25
        (0.5, 0.5),  # 1 - 0.5
        (0.9, 0.1),  # 1 - 0.9
    ],
)
def test_nu_zero_is_linear(h, expected):
    _check(SuperSpherical(dim=1), h, expected)


@pytest.mark.parametrize(
    "h, expected",
    [
        (0.25, 0.6328125),  # 1 - 1.5*0.25 + 0.5*0.015625
        (0.5, 0.3125),  # 1 - 1.5*0.5 + 0.5*0.125
        (0.75, 0.0859375),  # 1 - 1.5*0.75 + 0.5*0.421875
    ],
)
def test_nu_one_is_spherical(h, expected):
    _check(SuperSpherical(dim=3), h, expected)


def test_nu_two():
    # 1 - (15/8)*0.5 + (5/4)*0.5^3 - (3/8)*0.5^5
    # = 1 - 0.9375 + 0.15625 - 0.01171875 = 0.20703125
    _check(SuperSpherical(dim=3, nu=2.0), 0.5, 0.20703125)


def test_nu_three():
    # 1 - (35/16)*(0.5 - 0.5^3 + (3/5)*0.5^5 - 0.5^7/7) = 289/2048
    _check(SuperSpherical(dim=3, nu=3.0), 0.5, 289 / 2048)


@pytest.mark.parametrize("h", [0.1, 0.5, 0.8, 0.99])
def test_nu_half_is_circular(h):
    # integral = (h*sqrt(1-h^2) + asin(h))/2, value at 1 is pi/4
    expected = 1 - 2 / np.pi * (h * np.sqrt(1 - h**2) + np.arcsin(h))
    _check(SuperSpherical(dim=2), h, expected)


@pytest.mark.parametrize("h", [0.2, 0.5, 0.9])
def test_nu_three_halves(h):
    # integral = h*(1-h^2)^1.5/4 + 3*h*sqrt(1-h^2)/8 + 3*asin(h)/8
    # value at 1 is 3*pi/16
    integral = (
        h * (1 - h**2) ** 1.5 / 4
        + 3 * h * np.sqrt(1 - h**2) / 8
        + 3 * np.arcsin(h) / 8
    )
    expected = 1 - integral / (3 * np.pi / 16)
    _check(SuperSpherical(dim=3, nu=1.5), h, expected)


@pytest.mark.parametrize("h", [0.01, 0.1, 0.3, 0.7])
def test_upper_bound_nu(h):
    # nu = 50: (1-t^2)^50 has degree 100, so 80-point Gauss-Legendre
    # quadrature is exact up to rounding
    x, w = np.polynomial.legendre.leggauss(80)

    def integral(upper):
        t = upper * (x + 1) / 2
        return upper / 2 * np.sum(w * (1 - t**2) ** 50)

    expected = 1 - integral(h) / integral(1.0)
    _check(SuperSpherical(dim=3, nu=50.0), h, expected, tol=1e-8)


@pytest.mark.parametrize("nu", [1.0, 1.5, 2.0, 10.0])
def test_origin_is_one(nu):
    # 1 - 0 = 1
    _check(SuperSpherical(dim=3, nu=nu), 0.0, 1.0)


@pytest.mark.parametrize("nu", [1.0, 1.5, 2.0, 10.0])
def test_zero_beyond_support(nu):
    # h >= 1 gives 0
    h = np.array([1.0, 1.0001, 1.5, 10.0])
    _check(SuperSpherical(dim=3, nu=nu), h, np.zeros(4))


def test_array_input():
    h = np.array([0.0, 0.25, 0.5, 0.75, 1.0, 2.0])
    # spherical: 1 - 1.5*h + 0.5*h^3 below 1, else 0
    expected = np.array([1.0, 0.6328125, 0.3125, 0.0859375, 0.0, 0.0])
    result = SuperSpherical(dim=3).cor(h)
    assert np.shape(result) == h.shape
    np.testing.assert_allclose(result, expected, rtol=0, atol=1e-10)


def test_cor_takes_normalized_distance():
    # h is already normalized, so len_scale does not change cor(0.5) = 0.3125
    _check(SuperSpherical(dim=3, len_scale=7.0), 0.5, 0.3125)
