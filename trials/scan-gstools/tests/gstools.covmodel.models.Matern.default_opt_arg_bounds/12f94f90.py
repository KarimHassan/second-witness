import numpy as np
import pytest
from scipy.special import gamma, kv

from gstools.covmodel.models import Matern


def documented_rho(h, nu):
    # x = sqrt(nu) * h, with s = 1 and h = r / len_scale
    # rho = 2**(1 - nu) / Gamma(nu) * x**nu * K_nu(x)
    x = np.sqrt(nu) * np.asarray(h, dtype=float)
    return 2 ** (1 - nu) / gamma(nu) * x**nu * kv(nu, x)


@pytest.mark.parametrize("h", [0.1, 0.5, 1.0, 2.0, 5.0])
def test_cor_nu_half_is_exponential(h):
    model = Matern(nu=0.5)
    # nu = 1/2 reduces to exp(-x), x = sqrt(0.5) * h
    expected = np.exp(-np.sqrt(0.5) * h)
    assert model.cor(h) == pytest.approx(expected, rel=1e-8)


@pytest.mark.parametrize("h", [0.1, 0.5, 1.0, 2.0, 5.0])
def test_cor_nu_three_halves_closed_form(h):
    model = Matern(nu=1.5)
    # nu = 3/2 reduces to (1 + x) * exp(-x), x = sqrt(1.5) * h
    x = np.sqrt(1.5) * h
    expected = (1 + x) * np.exp(-x)
    assert model.cor(h) == pytest.approx(expected, rel=1e-8)


@pytest.mark.parametrize("h", [0.1, 0.5, 1.0, 2.0, 5.0])
def test_cor_nu_five_halves_closed_form(h):
    model = Matern(nu=2.5)
    # nu = 5/2 reduces to (1 + x + x**2 / 3) * exp(-x), x = sqrt(2.5) * h
    x = np.sqrt(2.5) * h
    expected = (1 + x + x**2 / 3) * np.exp(-x)
    assert model.cor(h) == pytest.approx(expected, rel=1e-8)


@pytest.mark.parametrize(
    "h, expected",
    [
        # nu = 1: rho = x * K_1(x), x = h; 1 * K_1(1) = 0.6019072302
        (1.0, 0.6019072301972346),
        # 2 * K_1(2) = 2 * 0.1398658818 = 0.2797317636
        (2.0, 0.2797317636330449),
    ],
)
def test_cor_nu_one_bessel_values(h, expected):
    model = Matern(nu=1.0)
    assert model.cor(h) == pytest.approx(expected, rel=1e-8)


def test_cor_default_nu_is_one():
    model = Matern()
    # default nu = 1, so rho(1) = 1 * K_1(1) = 0.6019072302
    assert model.cor(1.0) == pytest.approx(0.6019072301972346, rel=1e-8)


@pytest.mark.parametrize("nu", [0.2, 0.3, 0.8, 3.7, 10.0, 19.0])
def test_cor_general_nu_matches_documented_formula(nu):
    model = Matern(nu=nu)
    h = np.array([0.05, 0.3, 1.0, 2.5, 6.0])
    # documented formula evaluated in documented_rho
    expected = documented_rho(h, nu)
    np.testing.assert_allclose(model.cor(h), expected, rtol=1e-7)


@pytest.mark.parametrize("nu", [21.0, 25.0, 30.0])
def test_cor_large_nu_is_gaussian(nu):
    model = Matern(nu=nu)
    h = np.array([0.5, 1.0, 2.0, 4.0])
    # exp(-(h / 2)**2): exp(-0.0625), exp(-0.25), exp(-1), exp(-4)
    expected = np.exp(np.array([-0.0625, -0.25, -1.0, -4.0]))
    np.testing.assert_allclose(model.cor(h), expected, rtol=1e-10)


@pytest.mark.parametrize("nu", [0.2, 0.5, 1.0, 5.0, 25.0])
def test_cor_at_zero_is_one(nu):
    model = Matern(nu=nu)
    # limit of a normalized correlation function at h = 0 is 1
    assert model.cor(0.0) == pytest.approx(1.0, abs=1e-8)


@pytest.mark.parametrize("nu", [0.2, 1.0, 5.0, 19.0, 25.0])
def test_cor_is_finite_bounded_and_decreasing(nu):
    model = Matern(nu=nu)
    h = np.linspace(0.0, 10.0, 101)
    result = np.asarray(model.cor(h))
    assert np.all(np.isfinite(result))
    assert np.all(result >= 0.0)
    assert np.all(result <= 1.0 + 1e-8)
    assert np.all(np.diff(result) <= 1e-10)


@pytest.mark.parametrize("nu", [0.5, 1.5, 10.0, 25.0])
def test_cor_far_distance_vanishes(nu):
    model = Matern(nu=nu)
    # both exp(-sqrt(nu) * 1000) and exp(-500**2) are numerically zero
    assert model.cor(1000.0) == pytest.approx(0.0, abs=1e-12)


def test_cor_preserves_array_shape():
    model = Matern(nu=1.5)
    h = np.array([[0.1, 0.5], [1.0, 2.0]])
    x = np.sqrt(1.5) * h
    # (1 + x) * exp(-x) elementwise
    expected = (1 + x) * np.exp(-x)
    result = model.cor(h)
    assert np.shape(result) == (2, 2)
    np.testing.assert_allclose(result, expected, rtol=1e-8)


# LOOKS WRONG: the correlation uses sqrt(nu) * r / l (Gaussian limit exp(-(r / (2 l))**2)) and cites Rasmussen, but I would expect sqrt(2 * nu) * r / l (limit exp(-r**2 / (2 l**2))) from that source, so len_scale is not directly comparable with it.

# NOT SETTLED: the argument h of cor is not defined; should it be r / len_scale or s * r / len_scale when a non-default rescale s is set?
