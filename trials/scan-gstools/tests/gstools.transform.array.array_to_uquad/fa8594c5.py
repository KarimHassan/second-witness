import numpy as np
import pytest
from scipy.special import erf, ndtri

from gstools.transform.array import array_to_uquad

# From the U-quadratic definition on [a, b]:
#   beta = (a + b) / 2, h = (b - a) / 2, alpha = 12 / (b - a)**3
#   CDF F(y) = alpha / 3 * ((y - beta)**3 + h**3) = ((y - beta)**3 / h**3 + 1) / 2
#   mean = beta, variance = 3 / 20 * (b - a)**2 = 3 / 5 * h**2
# Mapping a normal value with z = (x - mean) / sqrt(var) by equal probability:
#   F(y) = Phi(z)  ->  y = beta + h * cbrt(2 * Phi(z) - 1)


def _normal_sample(mean, var, n=100001):
    """Deterministic, symmetric sample of normal quantiles."""
    probs = (np.arange(n) + 0.5) / n
    return mean + np.sqrt(var) * ndtri(probs)


@pytest.mark.parametrize(
    "prob, expected",
    [
        # y = 4 + 2 * cbrt(2 * prob - 1), for a = 2, b = 6
        (0.0005 + 0.4995, 4.0),  # 4 + 2 * cbrt(0) = 4
        (0.5625, 5.0),  # 4 + 2 * cbrt(0.125) = 4 + 2 * 0.5
        (0.4375, 3.0),  # 4 + 2 * cbrt(-0.125) = 4 - 2 * 0.5
        (0.756, 5.6),  # 4 + 2 * cbrt(0.512) = 4 + 2 * 0.8
        (0.244, 2.4),  # 4 + 2 * cbrt(-0.512) = 4 - 2 * 0.8
        (0.9995, 5.9933288),  # 4 + 2 * cbrt(0.999) = 4 + 2 * 0.9996664
    ],
)
def test_known_quantiles(prob, expected):
    mean, var = 1.5, 4.0
    # x = mean + sqrt(var) * Phi^-1(prob)
    field = np.array([mean + 2.0 * ndtri(prob)])
    result = array_to_uquad(field, mean=mean, var=var, a=2.0, b=6.0)
    np.testing.assert_allclose(result, [expected], rtol=0, atol=1e-4)


def test_asymmetric_bounds_around_zero():
    # a = -1, b = 9: beta = 4, h = 5
    field = np.array([ndtri(0.4375), 0.0, ndtri(0.756)])
    result = array_to_uquad(field, mean=0.0, var=1.0, a=-1.0, b=9.0)
    # 4 - 5 * 0.5 = 1.5 ; 4 + 0 = 4 ; 4 + 5 * 0.8 = 8
    np.testing.assert_allclose(result, [1.5, 4.0, 8.0], rtol=0, atol=1e-4)


def test_extreme_values_reach_bounds():
    field = np.array([-40.0, 40.0])
    result = array_to_uquad(field, mean=0.0, var=1.0, a=2.0, b=6.0)
    # Phi(-40) = 0 -> a = 2 ; Phi(40) = 1 -> b = 6
    np.testing.assert_allclose(result, [2.0, 6.0], rtol=0, atol=1e-8)


def test_output_within_bounds_and_monotonic():
    field = np.linspace(-6.0, 6.0, 1001)
    result = array_to_uquad(field, mean=0.0, var=1.0, a=-3.0, b=7.0)
    assert np.all(result >= -3.0 - 1e-8)
    assert np.all(result <= 7.0 + 1e-8)
    assert np.all(np.diff(result) >= 0.0)


def test_full_curve_matches_quantile_function():
    mean, var = -2.0, 9.0
    z = np.linspace(-3.0, 3.0, 62)  # even count, so z = 0 is not included
    result = array_to_uquad(mean + 3.0 * z, mean=mean, var=var, a=10.0, b=14.0)
    # 2 * Phi(z) - 1 = erf(z / sqrt(2)); beta = 12, h = 2
    expected = 12.0 + 2.0 * np.cbrt(erf(z / np.sqrt(2.0)))
    np.testing.assert_allclose(result, expected, rtol=1e-8)


def test_default_bounds_keep_given_mean_and_variance_pointwise():
    mean, var = 3.0, 2.4
    # var = 3 / 5 * h**2 -> h = sqrt(5 * 2.4 / 3) = sqrt(4) = 2 -> a = 1, b = 5
    probs = np.array([0.244, 0.4375, 0.5625, 0.756])
    field = mean + np.sqrt(var) * ndtri(probs)
    result = array_to_uquad(field, mean=mean, var=var)
    # 3 - 2*0.8 = 1.4 ; 3 - 2*0.5 = 2 ; 3 + 2*0.5 = 4 ; 3 + 2*0.8 = 4.6
    np.testing.assert_allclose(result, [1.4, 2.0, 4.0, 4.6], rtol=1e-8)


def test_default_bounds_keep_mean_and_variance_statistically():
    mean, var = 5.0, 7.0
    result = array_to_uquad(_normal_sample(mean, var), mean=mean, var=var)
    assert np.mean(result) == pytest.approx(5.0, abs=1e-3)
    assert np.var(result) == pytest.approx(7.0, rel=1e-3)


def test_calculated_mean_and_variance_are_kept():
    field = _normal_sample(-4.0, 2.4)
    result = array_to_uquad(field)
    assert np.mean(result) == pytest.approx(np.mean(field), abs=1e-3)
    assert np.var(result) == pytest.approx(np.var(field), rel=1e-3)
    # h = sqrt(5 * 2.4 / 3) = 2 -> a = -6, b = -2 (sample variance is ~2.4)
    assert np.min(result) == pytest.approx(-6.0, abs=1e-2)
    assert np.max(result) == pytest.approx(-2.0, abs=1e-2)


def test_calculated_mean_and_variance_with_given_bounds():
    field = _normal_sample(10.0, 25.0)
    result = array_to_uquad(field, a=0.0, b=1.0)
    z = (field - np.mean(field)) / np.std(field)
    # beta = 0.5, h = 0.5
    expected = 0.5 + 0.5 * np.cbrt(erf(z / np.sqrt(2.0)))
    np.testing.assert_allclose(result, expected, rtol=0, atol=1e-4)


def test_output_distribution_is_uquadratic():
    result = array_to_uquad(
        _normal_sample(0.0, 1.0), mean=0.0, var=1.0, a=2.0, b=6.0
    )
    points = np.array([2.5, 3.0, 4.0, 5.0, 5.5])
    # F(y) = (((y - 4) / 2)**3 + 1) / 2
    # 2.5: (-0.421875 + 1) / 2 = 0.2890625
    # 3.0: (-0.125 + 1) / 2 = 0.4375
    # 4.0: (0 + 1) / 2 = 0.5
    # 5.0: (0.125 + 1) / 2 = 0.5625
    # 5.5: (0.421875 + 1) / 2 = 0.7109375
    expected = [0.2890625, 0.4375, 0.5, 0.5625, 0.7109375]
    empirical = [np.mean(result <= p) for p in points]
    np.testing.assert_allclose(empirical, expected, rtol=0, atol=1e-4)


def test_shape_is_preserved():
    field = np.linspace(-2.0, 2.0, 24).reshape(2, 3, 4)
    result = array_to_uquad(field, mean=0.0, var=1.0, a=0.0, b=2.0)
    assert result.shape == (2, 3, 4)
    # beta = 1, h = 1
    expected = 1.0 + np.cbrt(erf(field / np.sqrt(2.0)))
    np.testing.assert_allclose(result, expected, rtol=1e-8)


# NOT SETTLED: "the variance will be calculated" does not give the estimator, so should it divide by N (ddof=0) or N-1 (ddof=1)?
# NOT SETTLED: when only one of a or b is given, should the other keep its mean-and-variance default independently, or be solved from the given bound to preserve the mean or the variance?
