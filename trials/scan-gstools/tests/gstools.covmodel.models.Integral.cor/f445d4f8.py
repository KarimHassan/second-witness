import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import erfc, exp1

from gstools.covmodel.models import Integral


def expint_ref(s, x):
    """E_s(x) = exp(-x) * int_0^inf exp(-x*u) * (1+u)**(-s) du, for x > 0."""
    val, _ = quad(
        lambda u: np.exp(-x * u) * (1.0 + u) ** (-s),
        0.0,
        np.inf,
        epsabs=0.0,
        epsrel=1e-12,
        limit=200,
    )
    return np.exp(-x) * val


def cor_ref(nu, h):
    """rho = nu/2 * E_{1+nu/2}(h**2)."""
    return nu / 2.0 * expint_ref(1.0 + nu / 2.0, h**2)


@pytest.mark.parametrize("nu", [0.1, 0.5, 1.0, 2.0, 3.7, 10.0, 50.0])
def test_cor_is_one_at_origin(nu):
    # E_s(0) = 1/(s-1) = 2/nu, so rho(0) = nu/2 * 2/nu = 1
    model = Integral(nu=nu)
    assert model.cor(0.0) == pytest.approx(1.0, abs=1e-6)


@pytest.mark.parametrize("h", [0.1, 0.5, 1.0, 2.0, 3.0])
def test_cor_default_nu_closed_form(h):
    # default nu = 1: 1/2 * E_{3/2}(h^2) = exp(-h^2) - sqrt(pi)*h*erfc(h)
    expected = np.exp(-(h**2)) - np.sqrt(np.pi) * h * erfc(h)
    assert Integral().cor(h) == pytest.approx(expected, rel=1e-7)


@pytest.mark.parametrize("h", [0.2, 1.0, 2.5])
def test_cor_nu_two(h):
    # nu = 2: 1 * E_2(x) = exp(-x) - x*E_1(x), with x = h^2
    x = h**2
    expected = np.exp(-x) - x * exp1(x)
    assert Integral(nu=2.0).cor(h) == pytest.approx(expected, rel=1e-7)


def test_cor_nu_two_at_one():
    # E_2(1) = exp(-1) - E_1(1) = 0.3678794412 - 0.2193839344 = 0.1484955068
    assert Integral(nu=2.0).cor(1.0) == pytest.approx(0.1484955068, rel=1e-7)


def test_cor_nu_four_at_one():
    # 2*E_3(1) = exp(-1) - E_2(1) = 0.3678794412 - 0.1484955068 = 0.2193839344
    assert Integral(nu=4.0).cor(1.0) == pytest.approx(0.2193839344, rel=1e-7)


@pytest.mark.parametrize("nu", [0.1, 0.5, 1.5, 3.7, 7.3, 25.0, 50.0])
@pytest.mark.parametrize("h", [0.05, 0.7, 1.3, 3.0])
def test_cor_general_nu_matches_integral(nu, h):
    # nu/2 * E_{1+nu/2}(h^2), evaluated by quadrature of the integral definition
    expected = cor_ref(nu, h)
    assert Integral(nu=nu).cor(h) == pytest.approx(expected, rel=1e-6)


def test_cor_array_input():
    h = np.array([[0.25, 0.5], [1.0, 2.0]])
    # nu = 1: exp(-h^2) - sqrt(pi)*h*erfc(h), element by element
    expected = np.exp(-(h**2)) - np.sqrt(np.pi) * h * erfc(h)
    result = Integral(nu=1.0).cor(h)
    assert np.shape(result) == h.shape
    np.testing.assert_allclose(result, expected, rtol=1e-7)


@pytest.mark.parametrize("nu", [0.3, 1.0, 5.0, 50.0])
def test_cor_decreasing_and_bounded(nu):
    # E_s(x) decreases in x, so rho decreases from 1 towards 0
    values = Integral(nu=nu).cor(np.linspace(0.01, 3.0, 100))
    assert np.all(np.diff(values) < 0)
    assert np.all(values > 0)
    assert np.all(values < 1)


def test_cor_approaches_gaussian_for_large_nu():
    h = np.linspace(0.1, 2.0, 20)
    # limit nu -> inf: exp(-h^2)
    gauss = np.exp(-(h**2))
    errors = [
        np.max(np.abs(Integral(nu=nu).cor(h) - gauss))
        for nu in (5.0, 20.0, 50.0)
    ]
    assert errors[0] > errors[1] > errors[2]
    # leading ratio (nu/2)/(nu/2 + h^2) gives an error of order 2/nu * O(1)
    assert errors[2] < 0.05


@pytest.mark.parametrize("len_scale", [0.5, 4.0])
def test_cor_takes_normalized_distance(len_scale):
    # h is already normalized, so len_scale and var do not enter
    model = Integral(len_scale=len_scale, var=3.0, nugget=0.5)
    # exp(-1) - sqrt(pi)*erfc(1)
    expected = np.exp(-1.0) - np.sqrt(np.pi) * erfc(1.0)
    assert model.cor(1.0) == pytest.approx(expected, rel=1e-7)


# NOT SETTLED: the correlation formula contains the rescale factor s, but `cor(h)` does not define h; for a non-default rescale, is h equal to r/len_scale or s*r/len_scale?
