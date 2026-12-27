import numpy as np
import pytest

from filterpy.kalman.kalman_filter import update_steadystate


def check(got, expected):
    got = np.asarray(got, dtype=float)
    expected = np.asarray(expected, dtype=float)
    assert got.shape == expected.shape
    np.testing.assert_allclose(got, expected, rtol=1e-6, atol=0)


def test_univariate_docstring_example():
    # x + K*(z - 1*x) = 1 + 1*(2 - 1) = 2
    got = update_steadystate(1, 2, 1)
    check(got, 2.0)


def test_univariate_floats_return_float():
    # 10 + 0.25*(14 - 10) = 11
    got = update_steadystate(10.0, 14.0, 0.25)
    assert isinstance(got, float)
    check(got, 11.0)


def test_univariate_with_scalar_H():
    # 3 + 0.5*(10 - 2*3) = 3 + 0.5*4 = 5
    got = update_steadystate(3.0, 10.0, 0.5, H=2.0)
    check(got, 5.0)


def test_univariate_negative_innovation():
    # 5 + 0.4*(-5 - 5) = 5 - 4 = 1
    got = update_steadystate(5.0, -5.0, 0.4)
    check(got, 1.0)


def test_z_none_leaves_scalar_unchanged():
    got = update_steadystate(7.5, None, 0.3)
    check(got, 7.5)


def test_z_none_leaves_vector_unchanged():
    x = np.array([[1.0], [2.0]])
    K = np.array([[0.5], [0.25]])
    H = np.array([[1.0, 0.0]])
    got = update_steadystate(x, None, K, H)
    check(got, [[1.0], [2.0]])


def test_multivariate_scalar_z():
    x = np.array([[1.0], [2.0]])
    K = np.array([[0.5], [0.25]])
    H = np.array([[1.0, 0.0]])
    # y = 5 - 1 = 4
    # x = [1 + 0.5*4, 2 + 0.25*4] = [3, 3]
    got = update_steadystate(x, 5.0, K, H)
    check(got, [[3.0], [3.0]])


@pytest.mark.parametrize("z", [
    [5.0, 10.0],
    np.array([5.0, 10.0]),
    np.array([[5.0], [10.0]]),
])
def test_multivariate_z_convertible_to_column(z):
    x = np.array([[1.0], [2.0]])
    K = np.array([[0.5, 0.1], [0.2, 0.25]])
    H = np.array([[1.0, 1.0], [0.0, 2.0]])
    # Hx = [1+2, 2*2] = [3, 4]; y = [5-3, 10-4] = [2, 6]
    # Ky = [0.5*2 + 0.1*6, 0.2*2 + 0.25*6] = [1.6, 1.9]
    # x = [1+1.6, 2+1.9] = [2.6, 3.9]
    got = update_steadystate(x, z, K, H)
    check(got, [[2.6], [3.9]])


def test_multivariate_default_H():
    x = np.array([[1.0], [2.0]])
    z = np.array([[3.0], [6.0]])
    K = np.array([[0.5, 0.0], [0.0, 0.25]])
    # y = z - x = [2, 4]; x = [1 + 0.5*2, 2 + 0.25*4] = [2, 3]
    got = update_steadystate(x, z, K)
    check(got, [[2.0], [3.0]])


@pytest.mark.parametrize("scale", [1e-12, 1e12])
def test_univariate_extreme_scale(scale):
    # (2 + 0.25*(6 - 2)) * scale = 3 * scale
    got = update_steadystate(2.0 * scale, 6.0 * scale, 0.25)
    check(got, 3.0 * scale)


@pytest.mark.parametrize("scale", [1e-12, 1e12])
def test_multivariate_extreme_scale(scale):
    x = np.array([[1.0], [2.0]]) * scale
    K = np.array([[0.5], [0.25]])
    H = np.array([[1.0, 0.0]])
    # y = (5 - 1)*scale = 4*scale
    # x = [1 + 2, 2 + 1]*scale = [3, 3]*scale
    got = update_steadystate(x, 5.0 * scale, K, H)
    check(got, np.array([[3.0], [3.0]]) * scale)


@pytest.mark.parametrize("unit", [1e-12, 1e12])
def test_measurement_in_other_units(unit):
    x = np.array([[1.0], [2.0]])
    H = np.array([[1.0, 0.0]]) * unit
    K = np.array([[0.5], [0.25]]) / unit
    # y = (5 - 1)*unit = 4*unit
    # K y = [0.5*4, 0.25*4] = [2, 1]; x = [3, 3]
    got = update_steadystate(x, 5.0 * unit, K, H)
    check(got, [[3.0], [3.0]])


def test_second_call_with_changed_gain():
    x = np.array([[1.0], [2.0]])
    H = np.array([[1.0, 0.0]])
    K = np.array([[0.5], [0.25]])
    # y = 4; x = [1 + 0.5*4, 2 + 0.25*4] = [3, 3]
    check(update_steadystate(x.copy(), 5.0, K, H), [[3.0], [3.0]])
    K[:] = [[0.25], [0.5]]
    # y = 4; x = [1 + 0.25*4, 2 + 0.5*4] = [2, 4]
    check(update_steadystate(x.copy(), 5.0, K, H), [[2.0], [4.0]])


def test_second_call_with_changed_H():
    x = np.array([[1.0], [2.0]])
    K = np.array([[0.5], [0.25]])
    H = np.array([[1.0, 0.0]])
    # y = 6 - 1 = 5; x = [1 + 2.5, 2 + 1.25] = [3.5, 3.25]
    check(update_steadystate(x.copy(), 6.0, K, H), [[3.5], [3.25]])
    H[:] = [[0.0, 1.0]]
    # y = 6 - 2 = 4; x = [1 + 2, 2 + 1] = [3, 3]
    check(update_steadystate(x.copy(), 6.0, K, H), [[3.0], [3.0]])


def test_second_call_without_H_after_call_with_H():
    # 3 + 0.5*(10 - 2*3) = 5
    check(update_steadystate(3.0, 10.0, 0.5, H=2.0), 5.0)
    # 3 + 0.5*(10 - 1*3) = 6.5
    check(update_steadystate(3.0, 10.0, 0.5), 6.5)


# LOOKS WRONG: H is documented as (dim_x, dim_x), expected (dim_z, dim_x), because a measurement function maps the state to measurement space.
# LOOKS WRONG: the example "update_steadystate(x, P, z, H)" does not match the signature, expected "update_steadystate(x, z, K, H)", because there is no P argument and K is required.
# LOOKS WRONG: the text says floats are returned "for x, P", expected only x, because the function neither takes nor returns a covariance.
# NOT SETTLED: the default H "value of 1" when dim_z differs from dim_x, should it broadcast, act as a rectangular identity, or be rejected?
