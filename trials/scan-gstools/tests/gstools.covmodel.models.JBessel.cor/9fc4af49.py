import math

import numpy as np
import pytest

from gstools.covmodel.models import JBessel

# All models use the default len_scale=1 and the standard rescale s=1,
# so the argument h of cor equals s*r/len_scale = r in the documented formula.

H = np.array([0.1, 0.5, 1.0, 2.0, math.pi, 4.5, 7.0, 10.0])


def series_rho(h, nu, terms=80):
    # J_nu(h) = sum_k (-1)^k (h/2)^(2k+nu) / (k! Gamma(k+nu+1)), hence
    # Gamma(nu+1) J_nu(h) / (h/2)^nu = sum_k t_k
    # with t_0 = 1 and t_k = t_(k-1) * (-(h^2)/4) / (k (nu+k))
    h = np.asarray(h, dtype=float)
    term = np.ones_like(h)
    total = np.ones_like(h)
    for k in range(1, terms):
        term = term * (-(h**2) / 4.0) / (k * (nu + k))
        total = total + term
    return total


@pytest.mark.parametrize("dim", [1, 2, 3])
def test_wave_model_for_nu_one_half(dim):
    model = JBessel(dim=dim, nu=0.5)
    # documented special case: rho(h) = sin(h) / h
    expected = np.sin(H) / H
    np.testing.assert_allclose(model.cor(H), expected, rtol=1e-9, atol=1e-12)


def test_wave_model_known_points():
    model = JBessel(dim=3, nu=0.5)
    # sin(pi/2) / (pi/2) = 2/pi
    assert model.cor(math.pi / 2) == pytest.approx(2 / math.pi)
    # sin(pi) / pi = 0
    assert model.cor(math.pi) == pytest.approx(0.0, abs=1e-12)
    # sin(3 pi/2) / (3 pi/2) = -2 / (3 pi)
    assert model.cor(3 * math.pi / 2) == pytest.approx(-2 / (3 * math.pi))


def test_nu_minus_one_half_in_1d_is_cosine():
    model = JBessel(dim=1, nu=-0.5)
    # J_{-1/2}(h) = sqrt(2/(pi h)) cos(h), Gamma(1/2) = sqrt(pi)
    # sqrt(pi) * sqrt(2/(pi h)) cos(h) * (h/2)^(1/2) = cos(h)
    np.testing.assert_allclose(model.cor(H), np.cos(H), rtol=1e-9, atol=1e-12)


def test_nu_three_halves_closed_form():
    model = JBessel(dim=3, nu=1.5)
    # J_{3/2}(h) = sqrt(2/(pi h)) (sin(h)/h - cos(h)), Gamma(5/2) = 3 sqrt(pi)/4
    # which gives rho(h) = 3 (sin(h) - h cos(h)) / h^3
    expected = 3 * (np.sin(H) - H * np.cos(H)) / H**3
    np.testing.assert_allclose(model.cor(H), expected, rtol=1e-8, atol=1e-12)


@pytest.mark.parametrize("dim", [1, 2, 3])
def test_default_nu_is_half_dimension(dim):
    model = JBessel(dim=dim)
    # documented default: nu = dim/2
    assert model.nu == pytest.approx(dim / 2)
    # series of the documented formula with nu = dim/2
    expected = series_rho(H, dim / 2)
    np.testing.assert_allclose(model.cor(H), expected, rtol=1e-8, atol=1e-11)


@pytest.mark.parametrize(
    "dim, nu",
    [(1, 0.0), (2, 0.0), (2, 0.3), (3, 1.0), (3, 2.7), (3, 10.0), (3, 50.0)],
)
def test_general_nu_matches_documented_formula(dim, nu):
    model = JBessel(dim=dim, nu=nu)
    # Gamma(nu+1) J_nu(h) / (h/2)^nu, summed as a power series
    expected = series_rho(H, nu)
    np.testing.assert_allclose(model.cor(H), expected, rtol=1e-7, atol=1e-11)


def test_order_zero_vanishes_at_first_bessel_root():
    model = JBessel(dim=2, nu=0.0)
    # rho = Gamma(1) J_0(h) / 1 = J_0(h); first root of J_0 is 2.404825557695773
    assert model.cor(2.404825557695773) == pytest.approx(0.0, abs=1e-10)


@pytest.mark.parametrize("dim", [1, 2, 3])
def test_correlation_at_origin_is_one(dim):
    model = JBessel(dim=dim)
    # J_nu(h) -> (h/2)^nu / Gamma(nu+1) for h -> 0, so rho(0) = 1
    assert model.cor(0.0) == pytest.approx(1.0)


@pytest.mark.parametrize("nu", [0.5, 1.5, 4.0])
def test_small_argument_behaviour(nu):
    model = JBessel(dim=3, nu=nu)
    h = np.array([1e-8, 1e-4, 1e-2])
    # leading terms of the series: 1 - h^2 / (4 (nu+1))
    expected = 1 - h**2 / (4 * (nu + 1))
    np.testing.assert_allclose(model.cor(h), expected, rtol=0, atol=1e-7)


def test_hole_effect_has_negative_correlation():
    model = JBessel(dim=3, nu=0.5)
    # sin(4.5) / 4.5 = -0.977530 / 4.5 = -0.217229
    assert model.cor(4.5) == pytest.approx(-0.217229, abs=1e-6)


def test_array_shape_is_preserved():
    model = JBessel(dim=3, nu=0.5)
    h = np.array([[0.5, 1.0, 1.5], [2.0, 2.5, 3.0]])
    result = model.cor(h)
    assert np.shape(result) == (2, 3)
    # elementwise sin(h) / h
    np.testing.assert_allclose(result, np.sin(h) / h, rtol=1e-9)


# NOT SETTLED: the docs give rho(r) with s*r/len_scale but do not define the argument of cor(h), so is h equal to r/len_scale or to s*r/len_scale when a non-default rescale s is set?
