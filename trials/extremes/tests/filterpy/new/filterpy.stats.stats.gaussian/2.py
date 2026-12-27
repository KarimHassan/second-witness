import math

import numpy as np
import pytest

from filterpy.stats.stats import gaussian


def check(got, expected):
    np.testing.assert_allclose(got, expected, rtol=1e-6, atol=0)


@pytest.mark.parametrize(
    "x, mean, var, expected",
    [
        # exp(-(1-2)^2/(2*3))/sqrt(2*pi*3) = exp(-1/6)/sqrt(6*pi) ~ 0.194970
        (1, 2, 3, math.exp(-1 / 6) / math.sqrt(6 * math.pi)),
        # exp(-49/4)/sqrt(4*pi) ~ 1.349857e-6
        (8, 1, 2, math.exp(-12.25) / math.sqrt(4 * math.pi)),
        # 1/sqrt(2*pi*1) ~ 0.3989422804
        (0, 0, 1, 1 / math.sqrt(2 * math.pi)),
        # z = (-5-(-3))/2 = -1; exp(-1/2)/sqrt(8*pi) ~ 0.1209853623
        (-5.0, -3.0, 4.0, math.exp(-0.5) / math.sqrt(8 * math.pi)),
    ],
)
def test_scalar_values(x, mean, var, expected):
    check(gaussian(x, mean, var), expected)


def test_scalar_unaffected_by_normed_false():
    # normed only concerns arrays; exp(-1/6)/sqrt(6*pi)
    expected = math.exp(-1 / 6) / math.sqrt(6 * math.pi)
    check(gaussian(1, 2, 3, normed=False), expected)


def test_symmetry_about_mean():
    # both are 2 from the mean: exp(-4/10)/sqrt(10*pi)
    expected = math.exp(-0.4) / math.sqrt(10 * math.pi)
    check(gaussian(1.0, 3.0, 5.0), expected)
    check(gaussian(5.0, 3.0, 5.0), expected)


@pytest.mark.parametrize("x", [[8, 7, 9], np.array([8.0, 7.0, 9.0])])
def test_array_unnormalized(x):
    expected = np.array([
        math.exp(-49 / 4),  # (8-1)^2 = 49
        math.exp(-36 / 4),  # (7-1)^2 = 36
        math.exp(-64 / 4),  # (9-1)^2 = 64
    ]) / math.sqrt(4 * math.pi)
    got = gaussian(x, 1, 2, normed=False)
    assert np.shape(got) == (3,)
    check(got, expected)


def test_array_default_preserves_relative_density():
    got = np.asarray(gaussian([8, 7, 9], 1, 2))
    assert got.shape == (3,)
    # g(7)/g(8) = exp((-36+49)/4) = exp(3.25)
    check(got[1] / got[0], math.exp(3.25))
    # g(9)/g(8) = exp((-64+49)/4) = exp(-3.75)
    check(got[2] / got[0], math.exp(-3.75))


@pytest.mark.parametrize(
    "x, mean, var, expected",
    [
        # peak, std 1e-12: 1/(sqrt(2*pi)*1e-12) ~ 3.989423e11
        (0.0, 0.0, 1e-24, 1e12 / math.sqrt(2 * math.pi)),
        # z = 1, std 2e-12: exp(-1/2)/(sqrt(2*pi)*2e-12) ~ 1.209854e11
        (3e-12, 1e-12, 4e-24, math.exp(-0.5) / math.sqrt(2 * math.pi) / 2e-12),
    ],
)
def test_tiny_scale_gives_large_density(x, mean, var, expected):
    check(gaussian(x, mean, var), expected)


@pytest.mark.parametrize(
    "x, mean, var, expected",
    [
        # peak, std 1e12: 1/(sqrt(2*pi)*1e12) ~ 3.989423e-13
        (0.0, 0.0, 1e24, 1e-12 / math.sqrt(2 * math.pi)),
        # z = 1, std 2e12: exp(-1/2)/(sqrt(2*pi)*2e12) ~ 1.209854e-13
        (3e12, 1e12, 4e24, math.exp(-0.5) / math.sqrt(2 * math.pi) / 2e12),
    ],
)
def test_huge_scale_gives_small_density(x, mean, var, expected):
    check(gaussian(x, mean, var), expected)


def test_array_tiny_scale_unnormalized():
    # std 1e-12, z = 0 and 1: [1, exp(-1/2)] * 1e12/sqrt(2*pi)
    expected = np.array([1.0, math.exp(-0.5)]) * 1e12 / math.sqrt(2 * math.pi)
    check(gaussian(np.array([0.0, 1e-12]), 0.0, 1e-24, normed=False), expected)


def test_array_huge_scale_unnormalized():
    # std 1e12, z = 0 and 1: [1, exp(-1/2)] * 1e-12/sqrt(2*pi)
    expected = np.array([1.0, math.exp(-0.5)]) * 1e-12 / math.sqrt(2 * math.pi)
    check(gaussian(np.array([0.0, 1e12]), 0.0, 1e24, normed=False), expected)


def test_second_call_with_changed_var():
    # var=1: exp(-1/2)/sqrt(2*pi)
    check(gaussian(1.0, 0.0, 1.0), math.exp(-0.5) / math.sqrt(2 * math.pi))
    # var=4: exp(-1/8)/sqrt(8*pi)
    check(gaussian(1.0, 0.0, 4.0), math.exp(-0.125) / math.sqrt(8 * math.pi))


def test_second_call_with_changed_mean():
    # mean=0: exp(-1/2)/sqrt(2*pi)
    check(gaussian(1.0, 0.0, 1.0), math.exp(-0.5) / math.sqrt(2 * math.pi))
    # mean=1: peak, 1/sqrt(2*pi)
    check(gaussian(1.0, 1.0, 1.0), 1 / math.sqrt(2 * math.pi))


def test_second_call_after_modifying_input_array():
    x = np.array([0.0, 1.0])
    # [1, exp(-1/2)]/sqrt(2*pi)
    check(gaussian(x, 0.0, 1.0, normed=False),
          np.array([1.0, math.exp(-0.5)]) / math.sqrt(2 * math.pi))
    x[0] = 2.0
    # [exp(-2), exp(-1/2)]/sqrt(2*pi)
    check(gaussian(x, 0.0, 1.0, normed=False),
          np.array([math.exp(-2.0), math.exp(-0.5)]) / math.sqrt(2 * math.pi))


# LOOKS WRONG: the array example with default normed=True shows raw pdf values, but `normed` says array output is normalized, so I would expect rescaled values or a default of False.
# LOOKS WRONG: "All must be scalars" is stated, but x is documented as "scalar or array-like" and an example passes a list.
# LOOKS WRONG: "0.101 denotes 10.1%" treats the result as a probability, but a pdf value is a density that has units of 1/x and can exceed 1.
# LOOKS WRONG: the return type is given as "float", but the array example returns an array.

# NOT SETTLED: the meaning of "normalize" for array input: should the output sum to 1, integrate to 1 over x, or be the unscaled pdf values shown in the example?
