import math

import numpy as np
import pytest

from filterpy.stats.stats import gaussian


def pdf(x, mean, var):
    # Gaussian density: exp(-(x - mean)^2 / (2*var)) / sqrt(2*pi*var)
    return math.exp(-((x - mean) ** 2) / (2.0 * var)) / math.sqrt(2.0 * math.pi * var)


@pytest.mark.parametrize(
    "x, mean, var, expected",
    [
        # 1/sqrt(2*pi) * exp(0) = 0.3989422804014327
        (0.0, 0.0, 1.0, 0.3989422804014327),
        # 1/sqrt(2*pi) * exp(-1/2) = 0.24197072451914337
        (1.0, 0.0, 1.0, 0.24197072451914337),
        # 1/sqrt(8*pi) * exp(-(7-5)^2/8) = 0.19947114 * 0.60653066 = 0.12098536225957168
        (7.0, 5.0, 4.0, 0.12098536225957168),
        # 1/sqrt(2*pi*0.01) * exp(0) = 10 * 0.3989422804014327 = 3.989422804014327
        (3.0, 3.0, 0.01, 3.989422804014327),
    ],
)
def test_scalar_known_values(x, mean, var, expected):
    assert gaussian(x, mean, var) == pytest.approx(expected, rel=1e-12)


def test_documented_equivalence_to_scipy_norm():
    # 1/sqrt(6*pi) * exp(-(1-2)^2/6) = 0.2303294 * 0.8464817 = 0.1949697
    expected = math.exp(-1.0 / 6.0) / math.sqrt(6.0 * math.pi)
    assert gaussian(1, 2, 3) == pytest.approx(expected, rel=1e-12)


def test_documented_scalar_example():
    # 1/sqrt(4*pi) * exp(-(8-1)^2/4) = 0.28209479 * exp(-12.25) = 1.3498566943461957e-06
    assert gaussian(8, 1, 2) == pytest.approx(1.3498566943461957e-06, rel=1e-12, abs=0)


@pytest.mark.parametrize("offset", [0.5, 1.0, 3.0])
def test_symmetric_about_mean(offset):
    # pdf depends on (x - mean)^2, so mean + offset and mean - offset are equal
    mean, var = -2.0, 1.5
    assert gaussian(mean + offset, mean, var) == pytest.approx(
        gaussian(mean - offset, mean, var), rel=1e-12
    )


@pytest.mark.parametrize("x", [-4.0, 0.0, 2.5])
def test_scalar_output_unaffected_by_normed(x):
    # normed applies only to array input, so both give pdf(x, 1, 2)
    expected = pdf(x, 1.0, 2.0)
    assert gaussian(x, 1.0, 2.0, normed=True) == pytest.approx(expected, rel=1e-12)
    assert gaussian(x, 1.0, 2.0, normed=False) == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("container", [list, tuple, np.array])
def test_array_unnormalized_values(container):
    # x = 8: 0.28209479 * exp(-49/4) = 1.34985669e-06
    # x = 7: 0.28209479 * exp(-36/4) = 3.48132630e-05
    # x = 9: 0.28209479 * exp(-64/4) = 3.17455867e-08
    result = gaussian(container([8, 7, 9]), 1, 2, normed=False)
    expected = [1.34985669e-06, 3.48132630e-05, 3.17455867e-08]
    np.testing.assert_allclose(result, expected, rtol=1e-8, atol=0)


def test_array_matches_scalar_evaluation():
    # each element is pdf(x_i, 0.5, 2.0)
    xs = np.array([-3.0, -1.0, 0.5, 2.0, 6.0])
    result = gaussian(xs, 0.5, 2.0, normed=False)
    expected = [pdf(x, 0.5, 2.0) for x in xs]
    np.testing.assert_allclose(result, expected, rtol=1e-12, atol=0)


def test_array_default_preserves_relative_densities():
    # normalizing is a rescaling, so ratios to the value at the mean stay exp(-d^2/(2*var))
    # d = 0, 1, 2 and var = 1: 1, exp(-0.5), exp(-2)
    result = np.asarray(gaussian(np.array([0.0, 1.0, 2.0]), 0.0, 1.0))
    expected = [1.0, math.exp(-0.5), math.exp(-2.0)]
    np.testing.assert_allclose(result / result[0], expected, rtol=1e-12, atol=0)


def test_input_array_not_modified():
    # the function returns a pdf for x; nothing documents in-place modification
    xs = np.array([8.0, 7.0, 9.0])
    gaussian(xs, 1, 2)
    np.testing.assert_array_equal(xs, [8.0, 7.0, 9.0])


# LOOKS WRONG: the array example (default normed=True) shows raw densities summing to about 3.6e-05, but `normed` says array output is normalized, so I would expect rescaled values or a default of False.
# LOOKS WRONG: "All must be scalars" contradicts "x : scalar or array-like" and the array example; I would expect only mean and var to be required to be scalars.
# LOOKS WRONG: "0.101 denotes 10.1%" treats the result as a probability, but a pdf value is a density that can exceed 1 (about 3.99 at the mean when var=0.01).
# LOOKS WRONG: the return type is given as "float", but the array example returns an array, so I would expect "float or ndarray".

# NOT SETTLED: "normalize" has no definition; should normed=True array output sum to 1, integrate to 1 over x (which needs a spacing), or be left as raw densities?
