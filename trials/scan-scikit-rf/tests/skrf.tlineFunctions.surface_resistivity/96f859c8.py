import numpy as np
import pytest

from skrf.tlineFunctions import skin_depth, surface_resistivity


def assert_close(actual, expected):
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=0)


@pytest.mark.parametrize(
    "f, rho, mu_r",
    [
        (1e3, 1.68e-8, 1.0),
        (1e9, 1.68e-8, 1.0),
        (10e9, 2.65e-8, 1.0),
        (60.0, 1.0e-7, 1000.0),
        (2.4e9, 1.1e-6, 100.0),
    ],
)
def test_equals_rho_over_skin_depth(f, rho, mu_r):
    # expected = rho / delta, with delta = skin_depth(f, rho, mu_r)
    expected = rho / skin_depth(f, rho, mu_r)
    assert_close(surface_resistivity(f, rho, mu_r), expected)


def test_array_frequency():
    f = np.array([1e6, 1e8, 1e10])
    rho, mu_r = 1.68e-8, 1.0
    # expected[i] = 1.68e-8 / skin_depth(f[i], 1.68e-8, 1.0)
    expected = np.array([rho / skin_depth(x, rho, mu_r) for x in f])
    result = surface_resistivity(f, rho, mu_r)
    assert np.shape(result) == (3,)
    assert_close(result, expected)


def test_list_frequency():
    f = [1e6, 1e8, 1e10]
    rho, mu_r = 1.68e-8, 1.0
    # expected[i] = 1.68e-8 / skin_depth(f[i], 1.68e-8, 1.0)
    expected = np.array([rho / skin_depth(x, rho, mu_r) for x in f])
    assert_close(surface_resistivity(f, rho, mu_r), expected)


def test_array_rho():
    f, mu_r = 1e9, 1.0
    rho = np.array([1.59e-8, 1.68e-8, 2.44e-8])
    # expected[i] = rho[i] / skin_depth(1e9, rho[i], 1.0)
    expected = np.array([r / skin_depth(f, r, mu_r) for r in rho])
    result = surface_resistivity(f, rho, mu_r)
    assert np.shape(result) == (3,)
    assert_close(result, expected)


def test_array_mu_r():
    f, rho = 1e9, 1.0e-7
    mu_r = np.array([1.0, 10.0, 600.0])
    # expected[i] = 1.0e-7 / skin_depth(1e9, 1.0e-7, mu_r[i])
    expected = np.array([rho / skin_depth(f, rho, m) for m in mu_r])
    result = surface_resistivity(f, rho, mu_r)
    assert np.shape(result) == (3,)
    assert_close(result, expected)


def test_keyword_arguments():
    # expected = 1.68e-8 / skin_depth(1e9, 1.68e-8, 1.0)
    expected = 1.68e-8 / skin_depth(1e9, 1.68e-8, 1.0)
    assert_close(surface_resistivity(f=1e9, rho=1.68e-8, mu_r=1.0), expected)


# NOT SETTLED: the skin depth formula, its mu_0 value and skin_depth's argument order are not given (these tests assume f, rho, mu_r and check no absolute value); is delta = sqrt(rho / (pi * f * mu_r * mu_0)) intended?
