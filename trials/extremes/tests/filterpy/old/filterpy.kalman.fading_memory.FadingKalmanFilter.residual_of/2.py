import numpy as np
import pytest

from filterpy.kalman.fading_memory import FadingKalmanFilter


def make_filter(x, F, H, alpha=1.02):
    """Build a filter and predict once, so the current and prior states agree."""
    H = np.array(H, dtype=float)
    f = FadingKalmanFilter(alpha=alpha, dim_x=H.shape[1], dim_z=H.shape[0])
    f.x = np.array(x, dtype=float).reshape(-1, 1)
    f.F = np.array(F, dtype=float)
    f.H = H
    f.predict()
    return f


def test_residual_of_position_measurement():
    f = make_filter(x=[1, 2], F=[[1, 1], [0, 1]], H=[[1, 0]])
    # predicted x = [1 + 2, 2] = [3, 2]; H x = 3; 5 - 3 = 2
    res = f.residual_of(np.array([[5.0]]))
    np.testing.assert_allclose(res, [[2.0]])


def test_residual_of_scalar_measurement():
    f = make_filter(x=[1, 2], F=[[1, 1], [0, 1]], H=[[1, 0]])
    # H x = 3; 5 - 3 = 2
    res = f.residual_of(5.0)
    np.testing.assert_allclose(res, [[2.0]])


def test_residual_of_negative_residual():
    f = make_filter(x=[1, 2], F=[[1, 1], [0, 1]], H=[[1, 0]])
    # H x = 3; -4 - 3 = -7
    res = f.residual_of(np.array([[-4.0]]))
    np.testing.assert_allclose(res, [[-7.0]])


def test_residual_of_two_dimensional_measurement():
    f = make_filter(
        x=[1, 2, 3, 4],
        F=np.eye(4),
        H=[[1, 0, 0, 0], [0, 0, 1, 0]],
    )
    # H x = [1, 3]; [10 - 1, -1 - 3] = [9, -4]
    res = f.residual_of(np.array([[10.0], [-1.0]]))
    assert res.shape == (2, 1)
    np.testing.assert_allclose(res, [[9.0], [-4.0]])


def test_residual_of_dense_measurement_function():
    f = make_filter(x=[4, 1], F=np.eye(2), H=[[2, -1], [0.5, 3]])
    # H x = [2*4 - 1*1, 0.5*4 + 3*1] = [7, 5]
    # residual = [7.5 - 7, 2 - 5] = [0.5, -3]
    res = f.residual_of(np.array([[7.5], [2.0]]))
    assert res.shape == (2, 1)
    np.testing.assert_allclose(res, [[0.5], [-3.0]])


def test_residual_of_exact_measurement_is_zero():
    f = make_filter(x=[4, 1], F=np.eye(2), H=[[2, -1], [0.5, 3]])
    # H x = [7, 5]; [7 - 7, 5 - 5] = [0, 0]
    res = f.residual_of(np.array([[7.0], [5.0]]))
    np.testing.assert_allclose(res, [[0.0], [0.0]], atol=1e-12)


def test_residual_of_includes_control_input_from_predict():
    f = FadingKalmanFilter(alpha=1.02, dim_x=2, dim_z=1)
    f.x = np.array([[1.0], [2.0]])
    f.F = np.array([[1.0, 1.0], [0.0, 1.0]])
    f.B = np.array([[0.5], [1.0]])
    f.H = np.array([[1.0, 0.0]])
    f.predict(u=np.array([[2.0]]))
    # F x = [3, 2]; B u = [1, 2]; predicted x = [4, 4]
    # H x = 4; 10 - 4 = 6
    res = f.residual_of(np.array([[10.0]]))
    np.testing.assert_allclose(res, [[6.0]])


@pytest.mark.parametrize("alpha", [1.0, 1.01, 2.0])
def test_residual_of_does_not_depend_on_alpha(alpha):
    f = make_filter(x=[1, 2], F=[[1, 1], [0, 1]], H=[[1, 0]], alpha=alpha)
    # alpha only affects covariance; predicted H x = 3; 8 - 3 = 5
    res = f.residual_of(np.array([[8.0]]))
    np.testing.assert_allclose(res, [[5.0]])


def test_residual_of_does_not_alter_filter_state():
    f = make_filter(x=[1, 2], F=[[1, 1], [0, 1]], H=[[1, 0]])
    names = ["x", "P", "x_prior", "P_prior", "x_post", "P_post",
             "F", "H", "Q", "R", "K", "y", "S", "z"]
    before = {name: np.array(getattr(f, name), copy=True) for name in names}

    f.residual_of(np.array([[100.0]]))

    for name in names:
        np.testing.assert_array_equal(np.array(getattr(f, name)), before[name],
                                      err_msg=name)


def test_residual_of_repeated_calls_give_same_result():
    f = make_filter(x=[1, 2], F=[[1, 1], [0, 1]], H=[[1, 0]])
    z = np.array([[5.0]])
    # H x = 3; 5 - 3 = 2, both times
    first = np.array(f.residual_of(z), copy=True)
    second = f.residual_of(z)
    np.testing.assert_allclose(first, [[2.0]])
    np.testing.assert_allclose(second, [[2.0]])
    np.testing.assert_array_equal(z, [[5.0]])


# LOOKS WRONG: the attribute list names `S` twice, the second time as "Inverse system uncertainty"; I would expect `SI` there, because one name cannot hold both S and its inverse.

# NOT SETTLED: after update(), is the residual measured against the current (posterior) state `x` or the predicted state `x_prior`?
# NOT SETTLED: for dim_z > 1, should a 1-D z of length dim_z be accepted, and if so is the residual returned as 1-D or as a (dim_z, 1) column?
