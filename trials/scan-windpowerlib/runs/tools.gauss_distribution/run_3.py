import numpy as np
import pytest

from windpowerlib.tools import gauss_distribution

# 1 / sqrt(2 * pi)
PEAK = 0.3989422804014327


def test_standard_normal_at_mean():
    # 1 / (1 * sqrt(2 pi)) * exp(0) = 0.3989422804014327
    expected = 0.3989422804014327
    assert gauss_distribution(0.0, 1.0) == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize(
    "x, expected",
    [
        # 0.3989422804014327 * exp(-1/2) = 0.24197072451914337
        (1.0, 0.24197072451914337),
        # 0.3989422804014327 * exp(-4/2) = 0.05399096651318806
        (2.0, 0.05399096651318806),
        # 0.3989422804014327 * exp(-9/2) = 0.004431848411938008
        (3.0, 0.004431848411938008),
    ],
)
def test_standard_normal_away_from_mean(x, expected):
    assert gauss_distribution(x, 1.0) == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize(
    "x, sigma, expected",
    [
        # 0.3989422804014327 / 2 = 0.19947114020071635
        (0.0, 2.0, 0.19947114020071635),
        # 0.19947114020071635 * exp(-4/8) = 0.12098536225957168
        (2.0, 2.0, 0.12098536225957168),
        # 0.19947114020071635 * exp(-16/8) = 0.02699548325659403
        (4.0, 2.0, 0.02699548325659403),
        # 0.3989422804014327 / 0.5 = 0.7978845608028654
        (0.0, 0.5, 0.7978845608028654),
        # 0.7978845608028654 * exp(-1/0.5) = 0.10798193302637613
        (1.0, 0.5, 0.10798193302637613),
    ],
)
def test_non_unit_standard_deviation(x, sigma, expected):
    assert gauss_distribution(x, sigma) == pytest.approx(expected, rel=1e-12)


def test_nonzero_mean():
    # 1 / (2 sqrt(2 pi)) * exp(-(8 - 5)^2 / (2 * 4))
    # = 0.19947114020071635 * exp(-1.125) = 0.06475879783294587
    expected = 0.06475879783294587
    result = gauss_distribution(8.0, 2.0, mean=5.0)
    assert result == pytest.approx(expected, rel=1e-12)


def test_negative_mean():
    # z = (-1 - (-3)) / 1 = 2, f = 0.3989422804014327 * exp(-2)
    expected = 0.05399096651318806
    result = gauss_distribution(-1.0, 1.0, mean=-3.0)
    assert result == pytest.approx(expected, rel=1e-12)


def test_mean_passed_positionally():
    # x equals mean, so f = 1 / (2 sqrt(2 pi)) = 0.19947114020071635
    expected = 0.19947114020071635
    assert gauss_distribution(7.0, 2.0, 7.0) == pytest.approx(
        expected, rel=1e-12)


def test_keyword_argument_names():
    # z = (3 - 1) / 2 = 1, f = 0.19947114020071635 * exp(-0.5)
    expected = 0.12098536225957168
    result = gauss_distribution(
        function_variable=3.0, standard_deviation=2.0, mean=1.0)
    assert result == pytest.approx(expected, rel=1e-12)


def test_default_mean_is_zero():
    # z = 1.5 / 1.5 = 1, f = 0.3989422804014327 / 1.5 * exp(-0.5)
    expected = PEAK / 1.5 * np.exp(-0.5)
    assert gauss_distribution(1.5, 1.5) == pytest.approx(expected, rel=1e-12)
    assert gauss_distribution(1.5, 1.5, mean=0) == pytest.approx(
        expected, rel=1e-12)


def test_integer_inputs():
    # z = (3 - 1) / 2 = 1, f = 0.19947114020071635 * exp(-0.5)
    expected = 0.12098536225957168
    assert gauss_distribution(3, 2, 1) == pytest.approx(expected, rel=1e-12)


def test_symmetry_about_mean():
    for offset in [0.1, 1.0, 2.5, 6.0]:
        left = gauss_distribution(4.0 - offset, 1.7, mean=4.0)
        right = gauss_distribution(4.0 + offset, 1.7, mean=4.0)
        assert left == pytest.approx(right, rel=1e-12)


def test_array_input():
    x = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
    # phi(0), phi(1), phi(2) of the standard normal density
    expected = np.array([
        0.05399096651318806,
        0.24197072451914337,
        0.3989422804014327,
        0.24197072451914337,
        0.05399096651318806,
    ])
    result = gauss_distribution(x, 1.0)
    np.testing.assert_allclose(result, expected, rtol=1e-12)


def test_input_array_not_modified():
    x = np.array([1.0, 2.0, 3.0])
    gauss_distribution(x, 2.0, mean=1.0)
    np.testing.assert_array_equal(x, np.array([1.0, 2.0, 3.0]))


def test_normalisation_mean_and_variance():
    mu, sigma = 3.0, 1.8
    x = np.linspace(mu - 12 * sigma, mu + 12 * sigma, 20001)
    f = gauss_distribution(x, sigma, mean=mu)
    dx = x[1] - x[0]
    # a probability density integrates to 1, with E[x] = mu, Var = sigma^2
    assert np.sum(f) * dx == pytest.approx(1.0, rel=1e-9)
    assert np.sum(x * f) * dx == pytest.approx(mu, rel=1e-9)
    # sigma^2 = 1.8^2 = 3.24
    assert np.sum((x - mu) ** 2 * f) * dx == pytest.approx(3.24, rel=1e-9)


# LOOKS WRONG: Returns says "Wind speed at hub height", I would expect the Gaussian probability density (units of 1/x), because the documented equation computes a density and not a wind speed.
# LOOKS WRONG: Returns says the data type depends on the type of `wind_speed`, I would expect it to depend on `function_variable`, because the signature has no `wind_speed` parameter.
# LOOKS WRONG: `function_variable` is typed as float while Returns lists pandas.Series or numpy.array, I would expect float, array or Series for both, because the two type statements do not match.
