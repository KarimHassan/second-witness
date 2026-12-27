import numpy as np
import pytest

from filterpy.kalman.square_root import SquareRootKalmanFilter


def make_filter(x, H, F=None):
    """Build a filter and predict once, so the current and prior states agree."""
    x = np.array(x, dtype=float).reshape(-1, 1)
    H = np.array(H, dtype=float)
    f = SquareRootKalmanFilter(dim_x=x.shape[0], dim_z=H.shape[0])
    f.x = x
    f.H = H
    f.F = np.eye(x.shape[0]) if F is None else np.array(F, dtype=float)
    f.predict()
    return f


def column(*values):
    return np.array(values, dtype=float).reshape(-1, 1)


def check(got, expected):
    got = np.asarray(got)
    assert got.shape == expected.shape
    np.testing.assert_allclose(got, expected, rtol=1e-6)


def test_residual_scalar_measurement():
    f = make_filter(x=[2, 3], H=[[1, 0]])
    # Hx = 1*2 + 0*3 = 2; y = 5 - 2 = 3
    check(f.residual_of(column(5)), column(3))


def test_residual_vector_measurement():
    f = make_filter(x=[2, -3, 4], H=[[1, 2, 0], [0, 1, 3]])
    # Hx = [2 - 6 + 0, 0 - 3 + 12] = [-4, 9]; y = [1 + 4, 20 - 9] = [5, 11]
    check(f.residual_of(column(1, 20)), column(5, 11))


def test_residual_uses_predicted_state():
    f = make_filter(x=[1, 2], H=[[1, 0]], F=[[1, 1], [0, 1]])
    # predicted x = [1 + 2, 2] = [3, 2]; Hx = 3; y = 10 - 3 = 7
    check(f.residual_of(column(10)), column(7))


def test_residual_negative():
    f = make_filter(x=[8, 1], H=[[2, 1]])
    # Hx = 16 + 1 = 17; y = 4 - 17 = -13
    check(f.residual_of(column(4)), column(-13))


def test_residual_very_small_values():
    f = make_filter(x=[2e-12, 3e-12], H=[[1, 1]])
    # Hx = 2e-12 + 3e-12 = 5e-12; y = 9e-12 - 5e-12 = 4e-12
    check(f.residual_of(column(9e-12)), column(4e-12))


def test_residual_very_large_values():
    f = make_filter(x=[2e12, 3e12], H=[[1, 1]])
    # Hx = 2e12 + 3e12 = 5e12; y = 9e12 - 5e12 = 4e12
    check(f.residual_of(column(9e12)), column(4e12))


def test_residual_does_not_alter_state():
    f = make_filter(x=[2, 3], H=[[1, 0]])
    names = ("x", "P", "x_prior", "P_prior", "x_post", "P_post",
             "H", "y", "z", "K")
    before = {name: np.copy(getattr(f, name)) for name in names}
    z = column(5)

    f.residual_of(z)

    for name in names:
        np.testing.assert_array_equal(getattr(f, name), before[name])
    np.testing.assert_array_equal(z, column(5))


def test_second_call_with_new_measurement():
    f = make_filter(x=[2, 3], H=[[1, 0]])
    # y = 5 - 2 = 3
    check(f.residual_of(column(5)), column(3))
    # y = -7 - 2 = -9
    check(f.residual_of(column(-7)), column(-9))


def test_second_call_after_changing_H():
    f = make_filter(x=[2, 3], H=[[1, 0]])
    z = column(10)
    # y = 10 - 2 = 8
    check(f.residual_of(z), column(8))
    f.H = np.array([[0.0, 2.0]])
    # Hx = 2*3 = 6; y = 10 - 6 = 4
    check(f.residual_of(z), column(4))


def test_second_call_after_changing_state_and_predicting():
    f = make_filter(x=[2, 3], H=[[1, 0]])
    z = column(10)
    # y = 10 - 2 = 8
    check(f.residual_of(z), column(8))
    f.x = column(7, 1)
    f.predict()
    # F = I, so predicted x = [7, 1]; y = 10 - 7 = 3
    check(f.residual_of(z), column(3))


# NOT SETTLED: which state the residual is measured against when x differs from x_prior (after update() or after assigning x without predict()); should it be z - H x or z - H x_prior?
