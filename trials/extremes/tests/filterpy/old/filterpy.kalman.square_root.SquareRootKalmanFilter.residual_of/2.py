import numpy as np
import pytest

from filterpy.kalman.square_root import SquareRootKalmanFilter


def make_filter(x, F, H):
    """Build a filter and predict once, so the current state equals the prior."""
    H = np.array(H, dtype=float)
    dim_z, dim_x = H.shape
    f = SquareRootKalmanFilter(dim_x=dim_x, dim_z=dim_z)
    f.x = np.array(x, dtype=float).reshape(dim_x, 1)
    f.F = np.array(F, dtype=float)
    f.H = H
    f.P = np.eye(dim_x) * 4.0
    f.Q = np.eye(dim_x) * 0.5
    f.R = np.eye(dim_z) * 2.0
    f.predict()
    return f


def test_scalar_residual():
    f = make_filter(x=[3], F=[[1]], H=[[2]])
    y = f.residual_of(np.array([[10.0]]))
    # prior x = 1*3 = 3; y = 10 - 2*3 = 4
    np.testing.assert_allclose(y, [[4.0]])


def test_negative_residual():
    f = make_filter(x=[5], F=[[1]], H=[[1]])
    y = f.residual_of(np.array([[2.0]]))
    # y = 2 - 1*5 = -3
    np.testing.assert_allclose(y, [[-3.0]])


def test_residual_uses_predicted_state():
    f = make_filter(x=[1, 2], F=[[1, 1], [0, 1]], H=[[1, 0]])
    y = f.residual_of(np.array([[7.0]]))
    # prior x = [1+2, 2] = [3, 2]; Hx = 3; y = 7 - 3 = 4
    np.testing.assert_allclose(y, [[4.0]])


def test_multidimensional_residual():
    f = make_filter(
        x=[1, -2, 3],
        F=np.eye(3),
        H=[[1, 2, 0], [0, -1, 4]],
    )
    y = f.residual_of(np.array([[5.0], [20.0]]))
    # Hx = [1*1 + 2*(-2) + 0*3, 0*1 + (-1)*(-2) + 4*3] = [-3, 14]
    # y = [5 - (-3), 20 - 14] = [8, 6]
    assert y.shape == (2, 1)
    np.testing.assert_allclose(y, [[8.0], [6.0]])


def test_zero_residual_when_measurement_matches_state():
    f = make_filter(x=[2, 3], F=np.eye(2), H=[[1, 1], [2, -1]])
    # Hx = [2 + 3, 2*2 - 3] = [5, 1]; y = z - Hx = [0, 0]
    y = f.residual_of(np.array([[5.0], [1.0]]))
    np.testing.assert_allclose(y, np.zeros((2, 1)), atol=1e-12)


def test_matches_measurement_of_state():
    f = make_filter(x=[4, 1], F=[[1, 2], [0, 1]], H=[[3, -1]])
    z = np.array([[20.0]])
    # prior x = [4 + 2*1, 1] = [6, 1]; Hx = 3*6 - 1 = 17; y = 20 - 17 = 3
    np.testing.assert_allclose(f.measurement_of_state(f.x), [[17.0]])
    np.testing.assert_allclose(f.residual_of(z), [[3.0]])


def test_matches_residual_of_update_step():
    f = make_filter(x=[1, 1], F=[[1, 1], [0, 1]], H=[[1, 0]])
    z = np.array([[6.0]])
    # prior x = [2, 1]; y = 6 - 2 = 4
    predicted = np.array(f.residual_of(z), copy=True)
    f.update(z)
    np.testing.assert_allclose(predicted, [[4.0]])
    np.testing.assert_allclose(f.y, predicted)


def test_does_not_alter_filter_state():
    f = make_filter(x=[1, 2], F=[[1, 1], [0, 1]], H=[[1, 0]])
    f.update(np.array([[4.0]]))
    f.predict()
    names = ("x", "P", "P1_2", "x_prior", "P_prior", "x_post", "P_post",
             "F", "H", "Q", "R", "y", "K", "z")
    before = {n: np.array(getattr(f, n), copy=True) for n in names}

    f.residual_of(np.array([[100.0]]))

    for n in names:
        np.testing.assert_array_equal(getattr(f, n), before[n], err_msg=n)


def test_does_not_modify_input_and_is_repeatable():
    f = make_filter(x=[2], F=[[3]], H=[[1]])
    z = np.array([[11.0]])
    first = np.array(f.residual_of(z), copy=True)
    second = f.residual_of(z)
    # prior x = 3*2 = 6; y = 11 - 6 = 5
    np.testing.assert_allclose(first, [[5.0]])
    np.testing.assert_allclose(second, [[5.0]])
    np.testing.assert_array_equal(z, [[11.0]])


# NOT SETTLED: which state the residual is measured against after an update (or a manual change to x), when x and x_prior differ; should residual_of use the current x or x_prior?
