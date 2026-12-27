import math

import numpy as np
import pytest

from filterpy.stats.stats import gaussian


def test_scalar_documented_equivalence():
    # var=3, (1-2)^2=1: exp(-1/6)/sqrt(2*pi*3) = 0.8464817 * 0.2303294 = 0.194970
    expected = math.exp(-1 / 6) / math.sqrt(6 * math.pi)
    assert gaussian(1, 2, 3) == pytest.approx(expected, rel=1e-12, abs=0)


def test_scalar_documented_example():
    # exp(-49/4)/sqrt(4*pi) = 4.785117e-6 * 0.2820948 = 1.349857e-6
    assert gaussian(8, 1, 2) == pytest.approx(1.3498566943461957e-06, rel=1e-12, abs=0)


def test_standard_normal_at_mean():
    # 1/sqrt(2*pi) = 0.3989422804014327
    assert gaussian(0, 0, 1) == pytest.approx(0.3989422804014327, rel=1e-12, abs=0)


def test_standard_normal_one_sigma():
    # exp(-1/2)/sqrt(2*pi) = 0.6065306597 * 0.3989422804 = 0.24197072451914337
    assert gaussian(1, 0, 1) == pytest.approx(0.24197072451914337, rel=1e-12, abs=0)


def test_third_argument_is_variance_not_standard_deviation():
    # var=4: exp(-4/8)/sqrt(8*pi) = 0.6065306597 * 0.1994711402 = 0.1209853623
    assert gaussian(2, 0, 4) == pytest.approx(0.12098536225957168, rel=1e-12, abs=0)


def test_density_can_exceed_one():
    # var=0.01 at the mean: 1/sqrt(2*pi*0.01) = 10/sqrt(2*pi) = 3.989422804014327
    assert gaussian(10, 10, 0.01) == pytest.approx(3.989422804014327, rel=1e-12, abs=0)


def test_symmetry_about_mean():
    # (-1-2)^2 = (5-2)^2 = 9, var=5: exp(-9/10)/sqrt(10*pi)
    expected = math.exp(-0.9) / math.sqrt(10 * math.pi)
    assert gaussian(-1, 2, 5) == pytest.approx(expected, rel=1e-12, abs=0)
    assert gaussian(5, 2, 5) == pytest.approx(expected, rel=1e-12, abs=0)


def test_normed_false_does_not_change_scalar():
    # normalization is documented for arrays only: exp(-1/6)/sqrt(6*pi)
    expected = math.exp(-1 / 6) / math.sqrt(6 * math.pi)
    assert gaussian(1, 2, 3, normed=False) == pytest.approx(expected, rel=1e-12, abs=0)


def test_array_documented_example():
    result = gaussian([8, 7, 9], 1, 2)
    # exp(-49/4)/sqrt(4*pi) = 1.34985669e-6
    # exp(-36/4)/sqrt(4*pi) = 3.48132630e-5
    # exp(-64/4)/sqrt(4*pi) = 3.17455867e-8
    expected = [1.34985669e-06, 3.48132630e-05, 3.17455867e-08]
    assert isinstance(result, np.ndarray)
    assert result == pytest.approx(expected, rel=1e-8, abs=0)


@pytest.mark.parametrize("container", [list, tuple, np.array])
def test_array_like_unnormalized_is_elementwise_pdf(container):
    result = gaussian(container([0.0, 1.0, -2.0]), 0, 1, normed=False)
    # exp(0)/sqrt(2*pi)    = 0.3989422804014327
    # exp(-1/2)/sqrt(2*pi) = 0.24197072451914337
    # exp(-2)/sqrt(2*pi)   = 0.05399096651318806
    expected = [0.3989422804014327, 0.24197072451914337, 0.05399096651318806]
    assert np.shape(result) == (3,)
    assert np.asarray(result) == pytest.approx(expected, rel=1e-12, abs=0)


# LOOKS WRONG: normed=True is the default and is said to normalize array output, but the array example shows raw densities (sum about 3.6e-5); I would expect a normalized result or a different description.
# LOOKS WRONG: "All must be scalars" contradicts "x : scalar or array-like" and the array example; I would expect only mean and var to be required scalars.
# LOOKS WRONG: "0.101 denotes 10.1%" treats a density as a probability; I would expect it to be described as density per unit of x, which can exceed 1.
# LOOKS WRONG: the return type is given as "float", but the array example returns an array; I would expect "float or ndarray".
# NOT SETTLED: "Normalize the output" has no formula; should normed=True make array values sum to 1, integrate to 1 over the x spacing, or only apply the Gaussian constant?
