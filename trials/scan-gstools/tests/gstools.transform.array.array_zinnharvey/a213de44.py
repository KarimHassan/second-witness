import numpy as np
import pytest
from statistics import NormalDist

from gstools.transform.array import array_zinnharvey

# Zinn & Harvey (2003), with z = (y - mean) / sqrt(var):
#   u = P(|Z| <= |z|) = 2*Phi(|z|) - 1
#   w = Phi^-1(u)
# |z| near 0 maps to low w and large |z| maps to high w. The connected
# region around the mean therefore has low values for w, so
#   conn="low":  out = mean + sqrt(var) * w
#   conn="high": out = mean - sqrt(var) * w

# |z| = Phi^-1((1 + u) / 2)
Z_ABS = np.array(
    [
        0.06270677794321385,  # u = 0.05, Phi^-1(0.525)
        0.31863936396437514,  # u = 0.25, Phi^-1(0.625)
        0.6744897501960817,  # u = 0.50, Phi^-1(0.75)
        1.1503493803760079,  # u = 0.75, Phi^-1(0.875)
        1.959963984540054,  # u = 0.95, Phi^-1(0.975)
    ]
)
# w = Phi^-1(u)
W = np.array(
    [
        -1.6448536269514722,  # Phi^-1(0.05)
        -0.6744897501960817,  # Phi^-1(0.25)
        0.0,  # Phi^-1(0.50)
        0.6744897501960817,  # Phi^-1(0.75)
        1.6448536269514722,  # Phi^-1(0.95)
    ]
)


def _normal_sample(n, mean, std):
    dist = NormalDist()
    q = np.array([dist.inv_cdf((i + 0.5) / n) for i in range(n)])
    np.random.default_rng(1234).shuffle(q)
    return mean + std * q


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_low_connectivity_standard_normal(sign):
    result = array_zinnharvey(sign * Z_ABS, conn="low", mean=0.0, var=1.0)
    # out = 0 + 1 * w
    np.testing.assert_allclose(result, W, atol=1e-8)


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_high_connectivity_standard_normal(sign):
    result = array_zinnharvey(sign * Z_ABS, conn="high", mean=0.0, var=1.0)
    # out = 0 - 1 * w
    np.testing.assert_allclose(result, -W, atol=1e-8)


def test_default_connectivity_is_high():
    result = array_zinnharvey(Z_ABS, mean=0.0, var=1.0)
    # out = -w
    np.testing.assert_allclose(result, -W, atol=1e-8)


@pytest.mark.parametrize("conn, factor", [("low", 1.0), ("high", -1.0)])
def test_given_mean_and_var(conn, factor):
    # mean = 3, var = 4, so std = 2 and y = 3 +/- 2*|z|
    signs = np.array([1.0, -1.0, 1.0, -1.0, 1.0])
    field = 3.0 + 2.0 * signs * Z_ABS
    result = array_zinnharvey(field, conn=conn, mean=3.0, var=4.0)
    # low: 3 + 2*w, high: 3 - 2*w
    np.testing.assert_allclose(result, 3.0 + factor * 2.0 * W, atol=1e-8)


def test_shape_is_preserved():
    field = np.array([Z_ABS, -Z_ABS])
    result = array_zinnharvey(field, conn="low", mean=0.0, var=1.0)
    assert result.shape == (2, 5)
    # both rows have the same |z|, so both equal w
    np.testing.assert_allclose(result, np.array([W, W]), atol=1e-8)


def test_high_and_low_are_reflections_about_mean():
    field = _normal_sample(1000, -2.0, 0.5)
    high = array_zinnharvey(field, conn="high", mean=-2.0, var=0.25)
    low = array_zinnharvey(field, conn="low", mean=-2.0, var=0.25)
    # (-2 - 0.5*w) + (-2 + 0.5*w) = -4
    np.testing.assert_allclose(high + low, -4.0, atol=1e-8)


@pytest.mark.parametrize("conn", ["low", "high"])
def test_marginal_distribution_is_preserved(conn):
    field = _normal_sample(20000, 5.0, 3.0)
    result = array_zinnharvey(field, conn=conn, mean=5.0, var=9.0)
    # the output is again N(5, 9), so sorted values match the input quantiles
    # (the discrete sample causes a small error, mostly in the tails)
    np.testing.assert_allclose(np.sort(result), np.sort(field), atol=0.1)
    assert np.mean(result) == pytest.approx(5.0, abs=0.01)
    assert np.std(result) == pytest.approx(3.0, abs=0.01)


def test_mean_is_calculated_if_none():
    # sample mean = (1 + 2 + 3 + 10) / 4 = 4
    field = np.array([1.0, 2.0, 3.0, 10.0])
    result = array_zinnharvey(field, conn="low", mean=None, var=9.0)
    expected = array_zinnharvey(field, conn="low", mean=4.0, var=9.0)
    np.testing.assert_allclose(result, expected, atol=1e-10)


@pytest.mark.parametrize("conn", ["low", "high"])
def test_mean_and_var_are_calculated_if_none(conn):
    field = _normal_sample(100000, 7.0, 2.0)
    result = array_zinnharvey(field, conn=conn)
    # large sample, so the choice of variance estimator is negligible
    # (std differs by a factor of about 1 + 1/(2*100000))
    expected = array_zinnharvey(
        field, conn=conn, mean=np.mean(field), var=np.var(field)
    )
    np.testing.assert_allclose(result, expected, atol=1e-3)


# NOT SETTLED: how the variance is calculated when var is None, which matters for small fields; should it be the population (ddof=0) or the sample (ddof=1) variance?
