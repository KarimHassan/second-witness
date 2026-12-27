import math

import numpy as np
import pytest

from filterpy.stats.stats import gaussian


def check(got, expected):
    np.testing.assert_allclose(got, expected, rtol=1e-6, atol=0)


def test_docstring_scalar_example():
    # exp(-(8-1)^2 / (2*2)) / sqrt(2*pi*2) = exp(-12.25) / sqrt(4*pi)
    # = 1.3498566943461957e-06
    check(gaussian(8, 1, 2), 1.3498566943461957e-06)


def test_scipy_equivalence_example():
    # exp(-(1-2)^2 / (2*3)) / sqrt(2*pi*3) = exp(-1/6) / sqrt(6*pi), about 0.19497
    check(gaussian(1, 2, 3), math.exp(-1 / 6) / math.sqrt(6 * math.pi))


def test_peak_of_standard_normal():
    # exp(0) / sqrt(2*pi) = 0.3989422804014327
    check(gaussian(0.0, 0.0, 1.0), 0.3989422804014327)


@pytest.mark.parametrize("x", [3.0, 7.0])
def test_symmetry_about_mean(x):
    # |x-5| = 2, var = 4: exp(-4/8) / sqrt(8*pi) = 0.12098536225957168
    check(gaussian(x, 5.0, 4.0), 0.12098536225957168)


def test_negative_x_and_mean():
    # (-4 - -1)^2 = 9, var = 9: exp(-0.5) / (3*sqrt(2*pi)) = 0.08065690817304779
    check(gaussian(-4.0, -1.0, 9.0), 0.08065690817304779)


def test_scalar_unaffected_by_normed_flag():
    # Normalization is documented only for arrays.
    # exp(-1/6) / sqrt(6*pi)
    expected = math.exp(-1 / 6) / math.sqrt(6 * math.pi)
    check(gaussian(1, 2, 3, normed=True), expected)
    check(gaussian(1, 2, 3, normed=False), expected)


@pytest.mark.parametrize("x", [[8, 7, 9], np.array([8.0, 7.0, 9.0])])
def test_array_unnormalized(x):
    # exp(-49/4)/sqrt(4*pi), exp(-36/4)/sqrt(4*pi), exp(-64/4)/sqrt(4*pi)
    expected = np.array([math.exp(-12.25), math.exp(-9.0), math.exp(-16.0)])
    expected /= math.sqrt(4 * math.pi)
    check(gaussian(x, 1, 2, normed=False), expected)


def test_very_large_density_from_tiny_scale():
    # std = 1e-12, z = 1: exp(-0.5)/sqrt(2*pi) / 1e-12 = 0.24197072451914337e12
    check(gaussian(1e-12, 0.0, 1e-24), 2.4197072451914337e11)


def test_very_small_density_from_huge_scale():
    # std = 1e12, z = 1: 0.24197072451914337 / 1e12
    check(gaussian(1e12, 0.0, 1e24), 2.4197072451914337e-13)


def test_tiny_scale_nonzero_mean():
    # std = 2e-12, z = (3e-12 - 1e-12)/2e-12 = 1
    # 0.24197072451914337 / 2e-12 = 1.2098536225957168e11
    check(gaussian(3e-12, 1e-12, 4e-24), 1.2098536225957168e11)


def test_huge_scale_nonzero_mean():
    # std = 2e12, z = (3e12 - 1e12)/2e12 = 1
    # 0.24197072451914337 / 2e12 = 1.2098536225957168e-13
    check(gaussian(3e12, 1e12, 4e24), 1.2098536225957168e-13)


def test_second_call_with_changed_variance():
    # var=1: exp(-0.5)/sqrt(2*pi) = 0.24197072451914337
    check(gaussian(1.0, 0.0, 1.0), 0.24197072451914337)
    # var=4: exp(-1/8)/sqrt(8*pi) = 0.17603266338214976
    check(gaussian(1.0, 0.0, 4.0), 0.17603266338214976)


def test_second_call_with_changed_mean():
    # mean=0: exp(-0.5)/sqrt(2*pi) = 0.24197072451914337
    check(gaussian(1.0, 0.0, 1.0), 0.24197072451914337)
    # mean=1: exp(0)/sqrt(2*pi) = 0.3989422804014327
    check(gaussian(1.0, 1.0, 1.0), 0.3989422804014327)


def test_second_call_after_modifying_same_array():
    x = np.array([0.0, 1.0])
    # exp(0)/sqrt(2*pi), exp(-0.5)/sqrt(2*pi)
    check(gaussian(x, 0.0, 1.0, normed=False),
          [0.3989422804014327, 0.24197072451914337])
    x[0] = 2.0
    # exp(-2)/sqrt(2*pi) = 0.05399096651318806
    check(gaussian(x, 0.0, 1.0, normed=False),
          [0.05399096651318806, 0.24197072451914337])


# LOOKS WRONG: `normed=True` (default) is said to normalize array output, but the array example returns raw densities; I would expect values summing to 1, or a different description, since the shown values sum to about 3.6e-5.
# LOOKS WRONG: "All must be scalars" is stated, but `x` is documented as "scalar or array-like" and has an array example; I would expect only `mean` and `var` to be required scalars.
# LOOKS WRONG: "0.101 denotes 10.1%" describes the result as a probability; I would expect it to be called a density, which has units of 1/x and can exceed 1.
# LOOKS WRONG: the return type is given as `float`, but the array example returns an array; I would expect "float or ndarray".

# NOT SETTLED: array normalization with `normed=True`: should the output be divided by its sum, integrated to 1 in some other way, or left as raw densities as the example shows?
