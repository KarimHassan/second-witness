import numpy as np
import pytest

from filterpy.kalman.kalman_filter import update_steadystate


def check(got, expected):
    np.testing.assert_allclose(got, expected, rtol=1e-6, atol=0)


def test_docstring_univariate_example():
    # 1 + 1 * (2 - 1*1) = 2
    check(update_steadystate(1, 2, 1), 2)


def test_scalar_default_H():
    got = update_steadystate(10.0, 14.0, 0.25)
    # 10 + 0.25 * (14 - 10) = 11
    check(got, 11.0)
    assert np.ndim(got) == 0
    assert isinstance(got, float)


def test_scalar_with_H():
    # 3 + 0.2 * (11 - 2*3) = 3 + 0.2*5 = 4
    check(update_steadystate(3.0, 11.0, 0.2, H=2.0), 4.0)


def test_scalar_negative_innovation():
    # 5 + 0.5 * (1 - 5) = 3
    check(update_steadystate(5.0, 1.0, 0.5), 3.0)


def test_z_none_scalar_unchanged():
    check(update_steadystate(7.5, None, 0.5, H=2.0), 7.5)


def test_z_none_vector_unchanged():
    x = np.array([[1.0], [2.0]])
    got = update_steadystate(x, None, np.array([[0.5], [0.25]]), np.array([[1.0, 0.0]]))
    check(got, [[1.0], [2.0]])
    check(x, [[1.0], [2.0]])


@pytest.mark.parametrize("z", [3.0, [3.0], np.array([3.0]), np.array([[3.0]])])
def test_scalar_measurement_vector_state(z):
    x = np.array([[1.0], [2.0]])
    K = np.array([[0.5], [0.25]])
    H = np.array([[1.0, 0.0]])
    got = update_steadystate(x, z, K, H)
    # y = 3 - 1 = 2; x = [1 + 0.5*2, 2 + 0.25*2] = [2, 2.5]
    assert got.shape == (2, 1)
    check(got, [[2.0], [2.5]])


@pytest.mark.parametrize("z", [[5.0, 6.0], np.array([5.0, 6.0]), np.array([[5.0], [6.0]])])
def test_multivariate(z):
    x = np.array([[1.0], [2.0]])
    K = np.array([[0.5, 0.1], [0.2, 0.3]])
    H = np.array([[1.0, 1.0], [0.0, 2.0]])
    got = update_steadystate(x, z, K, H)
    # Hx = [3, 4]; y = [2, 2]
    # x = [1 + 0.5*2 + 0.1*2, 2 + 0.2*2 + 0.3*2] = [2.2, 3.0]
    assert got.shape == (2, 1)
    check(got, [[2.2], [3.0]])


def test_multivariate_default_H():
    x = np.array([[1.0], [2.0]])
    K = np.array([[0.5, 0.0], [0.0, 0.2]])
    got = update_steadystate(x, np.array([[3.0], [5.0]]), K)
    # y = [2, 3]; x = [1 + 0.5*2, 2 + 0.2*3] = [2, 2.6]
    assert got.shape == (2, 1)
    check(got, [[2.0], [2.6]])


def test_rectangular_H():
    x = np.array([[1.0], [2.0], [3.0]])
    K = np.array([[0.5, 0.0], [0.1, 0.1], [0.0, 0.25]])
    H = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    got = update_steadystate(x, np.array([[3.0], [7.0]]), K, H)
    # y = [3-1, 7-3] = [2, 4]
    # x = [1 + 0.5*2, 2 + 0.1*2 + 0.1*4, 3 + 0.25*4] = [2, 2.6, 4]
    assert got.shape == (3, 1)
    check(got, [[2.0], [2.6], [4.0]])


@pytest.mark.parametrize("scale", [1e-12, 1e12])
def test_scalar_extreme_scale(scale):
    got = update_steadystate(10.0 * scale, 14.0 * scale, 0.25)
    # (10 + 0.25*(14 - 10)) * scale = 11 * scale
    check(got, 11.0 * scale)


@pytest.mark.parametrize("scale", [1e-12, 1e12])
def test_vector_extreme_scale(scale):
    x = np.array([[1.0], [2.0]]) * scale
    K = np.array([[0.5], [0.25]])
    H = np.array([[1.0, 0.0]])
    got = update_steadystate(x, 3.0 * scale, K, H)
    # [1 + 0.5*2, 2 + 0.25*2] * scale = [2, 2.5] * scale
    check(got, np.array([[2.0], [2.5]]) * scale)


@pytest.mark.parametrize("unit", [1e-12, 1e12])
def test_state_and_measurement_in_different_units(unit):
    # state is in units scaled by `unit`, measurement is not
    got = update_steadystate(3.0 * unit, 11.0, 0.2 * unit, H=2.0 / unit)
    # y = 11 - (2/unit)*(3*unit) = 5; x = 3*unit + 0.2*unit*5 = 4*unit
    check(got, 4.0 * unit)


def test_second_call_with_new_z():
    x = np.array([[1.0], [2.0]])
    K = np.array([[0.5], [0.25]])
    H = np.array([[1.0, 0.0]])
    first = update_steadystate(x, 3.0, K, H)
    second = update_steadystate(x, 5.0, K, H)
    # y = 3 - 1 = 2; x = [2, 2.5]
    check(first, [[2.0], [2.5]])
    # y = 5 - 1 = 4; x = [1 + 0.5*4, 2 + 0.25*4] = [3, 3]
    check(second, [[3.0], [3.0]])


def test_second_call_with_new_K_and_H():
    x = np.array([[1.0], [2.0]])
    z = np.array([[7.0]])
    update_steadystate(x, z, np.array([[0.5], [0.25]]), np.array([[1.0, 0.0]]))
    got = update_steadystate(x, z, np.array([[0.1], [0.2]]), np.array([[0.0, 1.0]]))
    # y = 7 - 2 = 5; x = [1 + 0.1*5, 2 + 0.2*5] = [1.5, 3]
    check(got, [[1.5], [3.0]])


# LOOKS WRONG: H is documented as (dim_x, dim_x), expected (dim_z, dim_x), because H maps the state into measurement space for z - Hx.
# LOOKS WRONG: the example `update_steadystate(x, P, z, H)` does not match the signature, expected `update_steadystate(x, z, K, H)`, since there is no P and K is required.
# LOOKS WRONG: the text says floats are returned "for x, P", expected only x, because the function takes no P and the Returns section lists only x.
