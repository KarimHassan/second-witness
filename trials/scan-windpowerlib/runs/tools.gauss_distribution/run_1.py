import numpy as np
import pytest

from windpowerlib.tools import gauss_distribution


def test_standard_normal_at_mean():
    # 1 / (1 * sqrt(2*pi)) * exp(0) = 0.3989422804014327
    assert gauss_distribution(0.0, 1.0) == pytest.approx(
        0.3989422804014327, rel=1e-12
    )


def test_standard_normal_one_sigma():
    # 0.3989422804014327 * exp(-0.5) (0.6065306597126334)
    # = 0.24197072451914337
    assert gauss_distribution(1.0, 1.0) == pytest.approx(
        0.24197072451914337, rel=1e-12
    )


def test_standard_normal_three_sigma():
    # 0.3989422804014327 * exp(-4.5) (0.011108996538242306)
    # = 0.0044318484119380075
    assert gauss_distribution(3.0, 1.0) == pytest.approx(
        0.0044318484119380075, rel=1e-12
    )


def test_wide_distribution_peak():
    # 0.3989422804014327 / 2 = 0.19947114020071635
    assert gauss_distribution(0.0, 2.0) == pytest.approx(
        0.19947114020071635, rel=1e-12
    )


def test_wide_distribution_one_sigma():
    # 0.19947114020071635 * exp(-2**2 / (2 * 2**2)) = ... * exp(-0.5)
    # = 0.12098536225957168
    assert gauss_distribution(2.0, 2.0) == pytest.approx(
        0.12098536225957168, rel=1e-12
    )


def test_narrow_distribution_off_center():
    # 0.3989422804014327 / 0.5 = 0.7978845608028654
    # exponent: -1**2 / (2 * 0.25) = -2; exp(-2) = 0.1353352832366127
    # product = 0.10798193302637613
    assert gauss_distribution(1.0, 0.5) == pytest.approx(
        0.10798193302637613, rel=1e-12
    )


def test_nonzero_mean():
    # 0.19947114020071635 * exp(-(8 - 5)**2 / (2 * 2**2))
    # = 0.19947114020071635 * exp(-1.125) (0.32465246735834974)
    # = 0.06475879783294587
    assert gauss_distribution(8.0, 2.0, mean=5.0) == pytest.approx(
        0.06475879783294587, rel=1e-12
    )


def test_negative_mean():
    # x - mu = -1 - (-3) = 2; 0.3989422804014327 * exp(-2)
    # = 0.05399096651318806
    assert gauss_distribution(-1.0, 1.0, mean=-3.0) == pytest.approx(
        0.05399096651318806, rel=1e-12
    )


def test_symmetry_about_mean():
    # (x - mu)**2 is the same for mu - 1.7 and mu + 1.7
    left = gauss_distribution(4.0 - 1.7, 1.3, mean=4.0)
    right = gauss_distribution(4.0 + 1.7, 1.3, mean=4.0)
    assert left == pytest.approx(right, rel=1e-12)


def test_array_input():
    # sigma = 1, mu = 0:
    # x = -2: 0.3989422804014327 * exp(-2) = 0.05399096651318806
    # x = -1: 0.3989422804014327 * exp(-0.5) = 0.24197072451914337
    # x =  0: 0.3989422804014327
    result = gauss_distribution(np.array([-2.0, -1.0, 0.0]), 1.0)
    expected = np.array(
        [0.05399096651318806, 0.24197072451914337, 0.3989422804014327]
    )
    np.testing.assert_allclose(result, expected, rtol=1e-12)


def test_integrates_to_one():
    # A normal density has unit area; mu +/- 10 sigma holds all but ~1e-23
    x = np.linspace(3.0 - 15.0, 3.0 + 15.0, 30001)
    y = gauss_distribution(x, 1.5, mean=3.0)
    # rectangle sum: step = 30 / 30000 = 0.001
    assert np.sum(y) * 0.001 == pytest.approx(1.0, abs=1e-9)


# LOOKS WRONG: Returns is described as "Wind speed at hub height" with a type depending on `wind_speed`, but I would expect the Gaussian density f(x) with a type depending on `function_variable`, since the equation computes no wind speed and there is no `wind_speed` parameter.
# LOOKS WRONG: `function_variable` is documented as float while the return type is pandas.Series or numpy.array, but I would expect the input and return types to correspond (float to float, array to array), since the equation is evaluated element by element.
