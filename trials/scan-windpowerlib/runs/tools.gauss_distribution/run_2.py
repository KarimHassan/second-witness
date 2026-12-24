import numpy as np
import pytest

from windpowerlib.tools import gauss_distribution

# 1 / sqrt(2 * pi)
INV_SQRT_2PI = 0.3989422804014327


@pytest.mark.parametrize(
    "x, sigma, mu, expected",
    [
        # z = 0: 0.3989422804014327 / 1
        (0.0, 1.0, 0.0, 0.3989422804014327),
        # z = 1: 0.3989422804014327 * exp(-0.5) (0.6065306597126334)
        (1.0, 1.0, 0.0, 0.24197072451914337),
        # z = 2: 0.3989422804014327 * exp(-2) (0.1353352832366127)
        (2.0, 1.0, 0.0, 0.05399096651318806),
        # sigma = 2, z = 0: 0.3989422804014327 / 2
        (0.0, 2.0, 0.0, 0.19947114020071635),
        # sigma = 2, z = 1: 0.24197072451914337 / 2
        (2.0, 2.0, 0.0, 0.12098536225957168),
        # sigma = 0.5, z = 0: 0.3989422804014327 / 0.5
        (0.0, 0.5, 0.0, 0.7978845608028654),
        # sigma = 0.5, z = 2: 0.05399096651318806 / 0.5
        (1.0, 0.5, 0.0, 0.10798193302637613),
        # mu = 1, sigma = 2, z = (3 - 1) / 2 = 1: 0.24197072451914337 / 2
        (3.0, 2.0, 1.0, 0.12098536225957168),
        # mu = -3, sigma = 1, z = (-1 - (-3)) / 1 = 2
        (-1.0, 1.0, -3.0, 0.05399096651318806),
    ],
)
def test_known_values(x, sigma, mu, expected):
    result = gauss_distribution(x, sigma, mu)
    assert result == pytest.approx(expected, rel=1e-12)


def test_default_mean_is_zero():
    # sigma = 2, x = 2, mu = 0: z = 1, 0.24197072451914337 / 2
    result = gauss_distribution(2.0, 2.0)
    assert result == pytest.approx(0.12098536225957168, rel=1e-12)


def test_keyword_arguments():
    # z = (5 - 7) / 4 = -0.5
    # 0.3989422804014327 / 4 * exp(-0.125) (0.8824969025845955)
    expected = INV_SQRT_2PI / 4 * 0.8824969025845955
    result = gauss_distribution(
        function_variable=5.0, standard_deviation=4.0, mean=7.0
    )
    assert result == pytest.approx(expected, rel=1e-12)


def test_integer_inputs():
    # z = (3 - 1) / 2 = 1: 0.24197072451914337 / 2
    result = gauss_distribution(3, 2, 1)
    assert result == pytest.approx(0.12098536225957168, rel=1e-12)


def test_array_input():
    x = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
    # z = x: values for |z| = 2, 1, 0 as computed from the equation
    expected = np.array(
        [
            0.05399096651318806,
            0.24197072451914337,
            0.3989422804014327,
            0.24197072451914337,
            0.05399096651318806,
        ]
    )
    result = gauss_distribution(x, 1.0)
    np.testing.assert_allclose(result, expected, rtol=1e-12)


def test_symmetry_about_mean():
    offsets = np.array([0.1, 0.7, 2.5, 6.0])
    left = gauss_distribution(4.0 - offsets, 1.7, 4.0)
    right = gauss_distribution(4.0 + offsets, 1.7, 4.0)
    np.testing.assert_allclose(left, right, rtol=1e-12)


@pytest.mark.parametrize("sigma, mu", [(0.3, 0.0), (1.0, -2.0), (3.5, 8.0)])
def test_integrates_to_one(sigma, mu):
    # A probability density integrates to 1; +-10 sigma holds all but ~1e-23
    x = np.linspace(mu - 10 * sigma, mu + 10 * sigma, 20001)
    step = 20 * sigma / 20000
    integral = np.sum(gauss_distribution(x, sigma, mu)) * step
    assert integral == pytest.approx(1.0, rel=1e-9)


# LOOKS WRONG: the Returns section says "Wind speed at hub height. Data type depends on the type of `wind_speed`", I would expect Gauss density values typed according to `function_variable`, because the equation gives a density and there is no `wind_speed` parameter.
# LOOKS WRONG: `function_variable` is documented as float but the return type as pandas.Series or numpy.array, I would expect both to allow float or array-like, because the equation is element-wise and a float input should give a scalar.
