import numpy as np
import pytest

from gstools import Exponential, Gaussian, Spherical
from gstools.cokriging.correlogram.markov import MarkovModel1


def make_exponential(cross_corr=0.5, secondary_var=9.0, **kwargs):
    # C_Z(h) = 4 * exp(-h / 10)
    model = Exponential(dim=1, var=4.0, len_scale=10.0, rescale=1.0)
    return MarkovModel1(model, cross_corr, secondary_var, **kwargs)


def test_zero_lag_equals_cross_covariance_from_correlation():
    mm1 = make_exponential()
    # C_YZ(0) = 0.5 * sqrt(9 * 4) = 3
    assert mm1.cross_covariance(0.0) == pytest.approx(3.0)


def test_value_at_one_length_scale():
    mm1 = make_exponential()
    # (3 / 4) * 4 * exp(-10 / 10) = 3 * exp(-1)
    assert mm1.cross_covariance(10.0) == pytest.approx(3.0 * np.exp(-1.0))


def test_scalar_input_gives_scalar_output():
    mm1 = make_exponential()
    result = mm1.cross_covariance(5.0)
    assert np.ndim(result) == 0
    # 3 * exp(-5 / 10) = 3 * exp(-0.5)
    assert result == pytest.approx(3.0 * np.exp(-0.5))


def test_array_input():
    mm1 = make_exponential()
    h = np.array([0.0, 5.0, 10.0, 20.0])
    # 3 * exp(-h / 10)
    expected = np.array(
        [3.0, 3.0 * np.exp(-0.5), 3.0 * np.exp(-1.0), 3.0 * np.exp(-2.0)]
    )
    result = mm1.cross_covariance(h)
    assert result.shape == (4,)
    np.testing.assert_allclose(result, expected)


def test_two_dimensional_array_keeps_shape():
    mm1 = make_exponential()
    h = np.array([[0.0, 10.0], [20.0, 30.0]])
    # 3 * exp(-h / 10)
    expected = np.array(
        [[3.0, 3.0 * np.exp(-1.0)], [3.0 * np.exp(-2.0), 3.0 * np.exp(-3.0)]]
    )
    result = mm1.cross_covariance(h)
    assert result.shape == (2, 2)
    np.testing.assert_allclose(result, expected)


def test_negative_correlation():
    mm1 = make_exponential(cross_corr=-0.5)
    # C_YZ(0) = -0.5 * sqrt(9 * 4) = -3, so C_YZ(10) = -3 * exp(-1)
    assert mm1.cross_covariance(10.0) == pytest.approx(-3.0 * np.exp(-1.0))


def test_zero_correlation_gives_zero_everywhere():
    mm1 = make_exponential(cross_corr=0.0)
    # C_YZ(0) = 0, so every lag is 0
    np.testing.assert_allclose(
        mm1.cross_covariance(np.array([0.0, 3.0, 30.0])), np.zeros(3)
    )


@pytest.mark.parametrize("cross_corr", [-1.0, 1.0])
def test_perfect_correlation(cross_corr):
    mm1 = make_exponential(cross_corr=cross_corr)
    # C_YZ(0) = +-1 * sqrt(9 * 4) = +-6
    assert mm1.cross_covariance(0.0) == pytest.approx(cross_corr * 6.0)


def test_means_do_not_affect_cross_covariance():
    mm1 = make_exponential(primary_mean=100.0, secondary_mean=-50.0)
    # covariance is independent of the means: 3 * exp(-1)
    assert mm1.cross_covariance(10.0) == pytest.approx(3.0 * np.exp(-1.0))


def test_spherical_model():
    model = Spherical(dim=2, var=2.0, len_scale=10.0, rescale=1.0)
    mm1 = MarkovModel1(model, 0.8, 8.0)
    # C_YZ(0) = 0.8 * sqrt(8 * 2) = 3.2
    # rho(5) = 1 - 1.5 * 0.5 + 0.5 * 0.125 = 0.3125
    # C_YZ = 3.2 * [1, 0.3125, 0] = [3.2, 1.0, 0]
    np.testing.assert_allclose(
        mm1.cross_covariance(np.array([0.0, 5.0, 15.0])),
        np.array([3.2, 1.0, 0.0]),
        atol=1e-12,
    )


def test_gaussian_model():
    model = Gaussian(dim=3, var=16.0, len_scale=2.0, rescale=1.0)
    mm1 = MarkovModel1(model, 0.25, 1.0)
    # C_YZ(0) = 0.25 * sqrt(1 * 16) = 1
    # C_YZ(4) = 1 * exp(-(4 / 2)^2) = exp(-4)
    assert mm1.cross_covariance(4.0) == pytest.approx(np.exp(-4.0))


# LOOKS WRONG: MM1 is said to imply rho_Y(h) = rho_Z(h), with both variables sharing one spatial structure; I would expect only rho_YZ(h) = rho_YZ(0) * rho_Z(h), because the MM1 screening assumption does not constrain the secondary variable's autocorrelation.

# NOT SETTLED: With a nugget in primary_model, is C_Z(0) the sill (var + nugget) or only var, and does C_Z(h) at h = 0 include the nugget?
