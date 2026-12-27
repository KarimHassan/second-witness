import numpy as np
import pytest

from filterpy.kalman.kalman_filter import update


def close(got, expected):
    np.testing.assert_allclose(got, expected, rtol=1e-6)


def scalar(value):
    return np.asarray(value).item()


def test_docstring_univariate_example():
    x, P = update(1, 2, 1, 1, 1)
    # y = 1 - 1*1 = 0; S = 2 + 1 = 3; K = 2/3
    close(scalar(x), 1.0)  # 1 + (2/3)*0
    close(scalar(P), 2.0 / 3.0)  # (1 - 2/3)*2


def test_float_inputs_return_floats():
    x, P = update(10.0, 4.0, 12.0, 1.0)
    assert isinstance(x, float)
    assert isinstance(P, float)
    # H = 1; y = 2; S = 5; K = 0.8
    close(x, 11.6)  # 10 + 0.8*2
    close(P, 0.8)  # (1 - 0.8)*4


def test_scalar_with_non_unit_H_return_all():
    x, P, y, K, S, ll = update(3.0, 2.0, 10.0, 1.0, H=2.0, return_all=True)
    close(scalar(y), 4.0)  # 10 - 2*3
    close(scalar(S), 9.0)  # 2*2*2 + 1
    close(scalar(K), 4.0 / 9.0)  # 2*2/9
    close(scalar(x), 43.0 / 9.0)  # 3 + (4/9)*4
    close(scalar(P), 2.0 / 9.0)  # (1 - (4/9)*2)*2
    # -0.5*(log(2*pi*9) + 4^2/9)
    close(ll, -0.5 * (np.log(18 * np.pi) + 16.0 / 9.0))


def test_partial_observation_with_scalar_z():
    x0 = np.array([[1.0], [2.0]])
    P0 = np.array([[4.0, 1.0], [1.0, 3.0]])
    H = np.array([[1.0, 0.0]])
    R = np.array([[1.0]])
    x, P, y, K, S, ll = update(x0, P0, 3.0, R, H, return_all=True)
    close(y, [[2.0]])  # 3 - 1
    close(S, [[5.0]])  # 4 + 1
    close(K, [[0.8], [0.2]])  # [4, 1]/5
    close(x, [[2.6], [2.4]])  # [1 + 0.8*2, 2 + 0.2*2]
    # P - K*S*K' = [[4-3.2, 1-0.8], [1-0.8, 3-0.2]]
    close(P, [[0.8, 0.2], [0.2, 2.8]])
    # -0.5*(log(2*pi*5) + 2^2/5)
    close(ll, -0.5 * (np.log(10 * np.pi) + 0.8))


def test_coupled_two_dimensional_measurement():
    x0 = np.array([[1.0], [1.0]])
    H = np.array([[1.0, 1.0], [0.0, 1.0]])
    z = np.array([[5.0], [3.0]])
    x, P, y, K, S, ll = update(x0, np.eye(2), z, np.eye(2), H, return_all=True)
    close(y, [[3.0], [2.0]])  # [5 - 2, 3 - 1]
    close(S, [[3.0, 1.0], [1.0, 2.0]])  # H*H' + I
    # H' * [[2, -1], [-1, 3]]/5
    close(K, [[0.4, -0.2], [0.2, 0.4]])
    close(x, [[1.8], [2.4]])  # [1 + 1.2 - 0.4, 1 + 0.6 + 0.8]
    close(P, [[0.6, -0.2], [-0.2, 0.4]])  # I - K*H
    # det(S) = 5; y' S^-1 y = (2*9 - 2*6 + 3*4)/5 = 3.6
    close(ll, -0.5 * (2 * np.log(2 * np.pi) + np.log(5.0) + 3.6))


def test_none_measurement_changes_nothing():
    x0 = np.array([[1.0], [2.0]])
    P0 = np.array([[4.0, 1.0], [1.0, 3.0]])
    x, P = update(x0, P0, None, np.array([[1.0]]), np.array([[1.0, 0.0]]))
    np.testing.assert_array_equal(x, [[1.0], [2.0]])
    np.testing.assert_array_equal(P, [[4.0, 1.0], [1.0, 3.0]])


@pytest.mark.parametrize("s", [1e-12, 1e12])
def test_scalar_extreme_units(s):
    x, P, y, K, S, ll = update(
        10.0 * s, 4.0 * s**2, 12.0 * s, 1.0 * s**2, H=1.0, return_all=True
    )
    close(scalar(x), 11.6 * s)  # (10 + 0.8*2)*s
    close(scalar(P), 0.8 * s**2)  # (1 - 0.8)*4*s^2
    close(scalar(y), 2.0 * s)  # (12 - 10)*s
    close(scalar(S), 5.0 * s**2)  # (4 + 1)*s^2
    close(scalar(K), 0.8)  # 4/5, unitless
    # -0.5*(log(2*pi*5*s^2) + (2s)^2/(5s^2))
    close(ll, -0.5 * (np.log(10 * np.pi) + 2 * np.log(s) + 0.8))


@pytest.mark.parametrize("s", [1e-12, 1e12])
def test_matrix_extreme_units(s):
    x0 = np.array([[1.0], [2.0]]) * s
    P0 = np.array([[4.0, 1.0], [1.0, 3.0]]) * s**2
    H = np.array([[1.0, 0.0]])
    R = np.array([[1.0]]) * s**2
    x, P = update(x0, P0, 3.0 * s, R, H)
    close(x, np.array([[2.6], [2.4]]) * s)  # unit-scaled [1+1.6, 2+0.4]
    close(P, np.array([[0.8, 0.2], [0.2, 2.8]]) * s**2)  # P - K*S*K'


def test_second_call_with_changed_R():
    x0 = np.array([[1.0], [2.0]])
    P0 = np.array([[4.0, 1.0], [1.0, 3.0]])
    H = np.array([[1.0, 0.0]])
    R = np.array([[1.0]])
    update(x0, P0, 3.0, R, H)
    R[0, 0] = 4.0
    x, P = update(x0, P0, 3.0, R, H)
    # S = 4 + 4 = 8; K = [0.5, 0.125]; y = 2
    close(x, [[2.0], [2.25]])  # [1 + 1, 2 + 0.25]
    # P - K*8*K' = [[4-2, 1-0.5], [1-0.5, 3-0.125]]
    close(P, [[2.0, 0.5], [0.5, 2.875]])


def test_second_call_with_changed_H():
    x0 = np.array([[1.0], [2.0]])
    P0 = np.array([[4.0, 1.0], [1.0, 3.0]])
    H = np.array([[1.0, 0.0]])
    R = np.array([[1.0]])
    update(x0, P0, 3.0, R, H)
    H[0] = [0.0, 1.0]
    x, P = update(x0, P0, 3.0, R, H)
    # y = 3 - 2 = 1; S = 3 + 1 = 4; K = [0.25, 0.75]
    close(x, [[1.25], [2.75]])  # [1 + 0.25, 2 + 0.75]
    # P - K*4*K' = [[4-0.25, 1-0.75], [1-0.75, 3-2.25]]
    close(P, [[3.75, 0.25], [0.25, 0.75]])


# LOOKS WRONG: H is documented as (dim_x, dim_x), I would expect (dim_z, dim_x), because H maps the state into measurement space and z has length dim_z.

# NOT SETTLED: with H omitted and dim_x > 1, "a value of 1" could mean the identity or a scalar or array of ones; which is intended, and what must dim_z be?
# NOT SETTLED: with z=None and return_all=True, what should be returned for y, K, S and log_likelihood?
