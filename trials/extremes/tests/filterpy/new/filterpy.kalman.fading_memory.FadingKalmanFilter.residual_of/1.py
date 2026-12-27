import numpy as np
import pytest

from filterpy.kalman.fading_memory import FadingKalmanFilter


def make_filter(x, H, F=None, alpha=1.02):
    """Build a filter and run one predict(), so current x and prior x coincide."""
    H = np.array(H, dtype=float)
    dim_z, dim_x = H.shape
    f = FadingKalmanFilter(alpha=alpha, dim_x=dim_x, dim_z=dim_z)
    f.x = np.array(x, dtype=float).reshape(dim_x, 1)
    f.H = H
    f.F = np.eye(dim_x) if F is None else np.array(F, dtype=float)
    f.predict()
    return f


def col(*values):
    return np.array(values, dtype=float).reshape(-1, 1)


def check(got, expected):
    assert np.shape(got) == expected.shape
    np.testing.assert_allclose(got, expected, rtol=1e-6)


def test_residual_scalar_measurement():
    f = make_filter(x=[2, 3], H=[[1, 0]], F=[[1, 1], [0, 1]])
    # predicted x = [2+3, 3] = [5, 3]; Hx = 5; 7 - 5 = 2
    check(f.residual_of(col(7)), col(2))


def test_residual_is_negative_when_measurement_below_prediction():
    f = make_filter(x=[2, 3], H=[[1, 0]], F=[[1, 1], [0, 1]])
    # predicted x = [5, 3]; 1 - 5 = -4
    check(f.residual_of(col(1)), col(-4))


def test_residual_vector_measurement():
    f = make_filter(x=[2, 3], H=[[1, 2], [3, 4]], F=[[1, 1], [0, 1]])
    # predicted x = [5, 3]
    # Hx = [1*5+2*3, 3*5+4*3] = [11, 27]; [20-11, 30-27] = [9, 3]
    check(f.residual_of(col(20, 30)), col(9, 3))


def test_residual_more_states_than_measurements():
    f = make_filter(x=[1, -2, 4], H=[[2, 0, 1], [0, 3, -1]])
    # Hx = [2*1+4, 3*(-2)-4] = [6, -10]; [10-6, 5-(-10)] = [4, 15]
    check(f.residual_of(col(10, 5)), col(4, 15))


@pytest.mark.parametrize("alpha", [1.0, 1.5])
def test_residual_with_different_alpha(alpha):
    f = make_filter(x=[5, 3], H=[[1, 0]], alpha=alpha)
    # 7 - 5 = 2; the residual formula contains no alpha
    check(f.residual_of(col(7)), col(2))


def test_residual_very_small_values():
    s = 1e-12
    f = make_filter(x=[2 * s, 3 * s], H=[[1, 0]], F=[[1, 1], [0, 1]])
    # predicted x = [5s, 3s]; 7s - 5s = 2s = 2e-12
    check(f.residual_of(col(7 * s)), col(2e-12))


def test_residual_very_large_values():
    s = 1e12
    f = make_filter(x=[2 * s, 3 * s], H=[[1, 0]], F=[[1, 1], [0, 1]])
    # predicted x = [5s, 3s]; 7s - 5s = 2s = 2e12
    check(f.residual_of(col(7 * s)), col(2e12))


def test_residual_second_call_with_new_measurement():
    f = make_filter(x=[5, 3], H=[[1, 0]])
    # 7 - 5 = 2
    check(f.residual_of(col(7)), col(2))
    # 11 - 5 = 6
    check(f.residual_of(col(11)), col(6))


def test_residual_second_call_after_changing_H():
    f = make_filter(x=[5, 3], H=[[1, 0]])
    # 20 - 5 = 15
    check(f.residual_of(col(20)), col(15))
    f.H = np.array([[2.0, 1.0]])
    # 20 - (2*5 + 3) = 7
    check(f.residual_of(col(20)), col(7))


def test_residual_second_call_after_new_state_and_predict():
    f = make_filter(x=[5, 3], H=[[1, 0]])
    # 20 - 5 = 15
    check(f.residual_of(col(20)), col(15))
    f.x = col(8, 1)
    f.predict()  # F = I, so predicted x = [8, 1]
    # 20 - 8 = 12
    check(f.residual_of(col(20)), col(12))


def test_residual_of_does_not_alter_filter_state():
    f = make_filter(x=[2, 3], H=[[1, 0]], F=[[1, 1], [0, 1]])
    names = ["x", "P", "x_prior", "P_prior", "x_post", "P_post",
             "F", "H", "Q", "R", "y", "K", "S"]
    before = {name: np.copy(getattr(f, name)) for name in names}
    z = col(7)

    f.residual_of(z)

    for name in names:
        np.testing.assert_array_equal(getattr(f, name), before[name], err_msg=name)
    np.testing.assert_array_equal(z, col(7))


# LOOKS WRONG: the attribute list names "S" twice, the second as "Inverse system uncertainty"; I would expect "SI" there, because S and its inverse are different quantities.

# NOT SETTLED: residual_of does not say which state it subtracts from z; after update(), or after assigning x without predict(), should it use the current x or x_prior?
