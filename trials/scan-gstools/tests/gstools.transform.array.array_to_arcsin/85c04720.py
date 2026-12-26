import math
from statistics import NormalDist

import numpy as np
import pytest

from gstools.transform.array import array_to_arcsin

# The transform of a normal value x to the arcsine distribution on [a, b]:
#   u = Phi((x - mean) / sqrt(var))             (normal CDF)
#   y = a + (b - a) * sin^2(pi * u / 2)         (arcsine quantile function)
#     = (a + b) / 2 - (b - a) / 2 * cos(pi * u)
# The arcsine distribution on [a, b] has
#   mean = (a + b) / 2 and var = (b - a)^2 / 8,
# so keeping mean and variance means
#   a = mean - sqrt(2 * var) and b = mean + sqrt(2 * var).


def normal_values(probabilities, mean=0.0, var=1.0):
    dist = NormalDist(mean, math.sqrt(var))
    return np.array([dist.inv_cdf(p) for p in probabilities])


def normal_sample(n, mean, var):
    return normal_values((np.arange(n) + 0.5) / n, mean, var)


PROBS = [0.25, 1 / 3, 0.5, 2 / 3, 0.75]


def test_known_quantiles_on_unit_interval():
    field = normal_values(PROBS)
    result = array_to_arcsin(field, mean=0.0, var=1.0, a=0.0, b=1.0)
    expected = [
        (1 - math.sqrt(2) / 2) / 2,  # sin^2(pi/8) = 0.146447
        0.25,  # sin^2(pi/6) = (1/2)^2
        0.5,  # sin^2(pi/4) = 1/2
        0.75,  # sin^2(pi/3) = 3/4
        (1 + math.sqrt(2) / 2) / 2,  # sin^2(3pi/8) = 0.853553
    ]
    np.testing.assert_allclose(result, expected, rtol=1e-7)


def test_given_bounds_with_nonstandard_mean_and_var():
    field = normal_values(PROBS, mean=5.0, var=9.0)
    result = array_to_arcsin(field, mean=5.0, var=9.0, a=-2.0, b=6.0)
    expected = [
        2 - 2 * math.sqrt(2),  # -2 + 8 * sin^2(pi/8) = 2 - 4*cos(pi/4)
        0.0,  # -2 + 8 * 1/4
        2.0,  # -2 + 8 * 1/2
        4.0,  # -2 + 8 * 3/4
        2 + 2 * math.sqrt(2),  # -2 + 8 * sin^2(3pi/8) = 2 + 4*cos(pi/4)
    ]
    np.testing.assert_allclose(result, expected, rtol=1e-7, atol=1e-7)


def test_default_bounds_keep_given_mean_and_var():
    field = normal_values(PROBS, mean=2.0, var=4.0)
    result = array_to_arcsin(field, mean=2.0, var=4.0)
    expected = [
        0.0,  # 2 - sqrt(8) * cos(pi/4) = 2 - 2
        2 - math.sqrt(2),  # 2 - sqrt(8) * cos(pi/3) = 2 - sqrt(8)/2
        2.0,  # 2 - sqrt(8) * cos(pi/2)
        2 + math.sqrt(2),  # 2 - sqrt(8) * cos(2pi/3) = 2 + sqrt(8)/2
        4.0,  # 2 - sqrt(8) * cos(3pi/4) = 2 + 2
    ]
    np.testing.assert_allclose(result, expected, rtol=1e-7, atol=1e-7)


def test_mean_is_calculated_from_field():
    # symmetric about 10, so the field mean is 10
    field = normal_values([0.25, 0.5, 0.75], mean=10.0, var=4.0)
    result = array_to_arcsin(field, var=4.0, a=0.0, b=1.0)
    expected = [
        (1 - math.sqrt(2) / 2) / 2,  # sin^2(pi/8)
        0.5,  # sin^2(pi/4)
        (1 + math.sqrt(2) / 2) / 2,  # sin^2(3pi/8)
    ]
    np.testing.assert_allclose(result, expected, rtol=1e-7)


def test_var_is_calculated_from_field():
    # large sample, so any usual variance estimator is close to 4
    field = normal_sample(20001, mean=3.0, var=4.0)
    result = array_to_arcsin(field, mean=3.0, a=0.0, b=1.0)
    expected = array_to_arcsin(field, mean=3.0, var=4.0, a=0.0, b=1.0)
    np.testing.assert_allclose(result, expected, atol=1e-3)


@pytest.mark.parametrize("mean, var", [(0.0, 1.0), (-7.0, 0.25), (50.0, 16.0)])
def test_default_output_keeps_sample_mean_and_var(mean, var):
    field = normal_sample(20001, mean, var)
    result = array_to_arcsin(field)
    # arcsine with a, b = mean -/+ sqrt(2 var) has the same mean and var
    assert np.mean(result) == pytest.approx(mean, abs=1e-6 * math.sqrt(var))
    assert np.var(result) == pytest.approx(var, rel=1e-2)
    assert result.min() >= mean - math.sqrt(2 * var) * 1.001
    assert result.max() <= mean + math.sqrt(2 * var) * 1.001


def test_output_follows_arcsine_cdf():
    field = normal_sample(20001, mean=0.0, var=1.0)
    result = array_to_arcsin(field, mean=0.0, var=1.0, a=1.0, b=3.0)
    for x in [1.1, 1.5, 2.0, 2.5, 2.9]:
        # F(x) = 2/pi * arcsin(sqrt((x - a) / (b - a))), with b - a = 2
        expected = 2 / math.pi * math.asin(math.sqrt((x - 1.0) / 2.0))
        assert np.mean(result <= x) == pytest.approx(expected, abs=1e-3)


def test_values_stay_within_bounds_and_keep_order():
    field = np.array([-6.0, -2.0, -0.5, 0.0, 0.5, 2.0, 6.0])
    result = array_to_arcsin(field, mean=0.0, var=1.0, a=-1.0, b=4.0)
    assert np.all(result >= -1.0)
    assert np.all(result <= 4.0)
    assert np.all(np.diff(result) > 0)


def test_shape_is_preserved():
    field = normal_values([0.25, 0.5, 0.75, 0.75, 0.5, 0.25]).reshape(2, 3)
    result = array_to_arcsin(field, mean=0.0, var=1.0, a=0.0, b=1.0)
    low = (1 - math.sqrt(2) / 2) / 2  # sin^2(pi/8)
    high = (1 + math.sqrt(2) / 2) / 2  # sin^2(3pi/8)
    expected = np.array([[low, 0.5, high], [high, 0.5, low]])
    assert result.shape == (2, 3)
    np.testing.assert_allclose(result, expected, rtol=1e-7)


# LOOKS WRONG: the `var` entry says "If None is given, the mean will be calculated", I would expect "the variance will be calculated", because this parameter is the variance and `mean` has its own entry.

# NOT SETTLED: the variance estimator when `var` is None; should it be the population variance (ddof=0) or the sample variance (ddof=1)?
# NOT SETTLED: the other bound when only one of `a` or `b` is given; should it stay at mean -/+ sqrt(2*var), or be chosen to preserve the mean or the variance?
