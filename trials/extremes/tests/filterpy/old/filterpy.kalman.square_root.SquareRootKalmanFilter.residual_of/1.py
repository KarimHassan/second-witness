import numpy as np
import pytest

from filterpy.kalman.square_root import SquareRootKalmanFilter


def make_predicted_filter(x, F, H):
    """Build a filter and predict once, so the current state and the prior agree."""
    x = np.array(x, dtype=float)
    H = np.array(H, dtype=float)
    f = SquareRootKalmanFilter(dim_x=x.shape[0], dim_z=H.shape[0])
    f.x = x
    f.F = np.array(F, dtype=float)
    f.H = H
    f.predict()
    return f


def snapshot(f):
    names = ["x", "P", "P1_2", "x_prior", "P_prior", "x_post", "P_post",
             "F", "H", "Q", "Q1_2", "R", "R1_2", "y", "K", "z"]
    return {name: np.array(getattr(f, name), copy=True) for name in names}


def assert_unchanged(f, before):
    after = snapshot(f)
    for name, value in before.items():
        np.testing.assert_array_equal(after[name], value, err_msg=name)


def test_scalar_measurement_residual():
    f = make_predicted_filter(x=[[2], [3]], F=[[1, 1], [0, 1]], H=[[1, 0]])
    # predicted x = [1*2 + 1*3, 0*2 + 1*3] = [5, 3]; Hx = 1*5 + 0*3 = 5
    result = f.residual_of(np.array([[7.0]]))
    # 7 - 5 = 2
    np.testing.assert_allclose(result, np.array([[2.0]]))
    assert result.shape == (1, 1)


def test_vector_measurement_residual():
    f = make_predicted_filter(
        x=[[1], [2], [3]], F=np.eye(3), H=[[1, 2, 0], [0, -1, 4]])
    # Hx = [1*1 + 2*2 + 0*3, 0*1 - 1*2 + 4*3] = [5, 10]
    result = f.residual_of(np.array([[4.0], [12.5]]))
    # [4 - 5, 12.5 - 10] = [-1, 2.5]
    np.testing.assert_allclose(result, np.array([[-1.0], [2.5]]))
    assert result.shape == (2, 1)


def test_more_measurements_than_states():
    f = make_predicted_filter(
        x=[[3], [-2]], F=np.eye(2), H=[[1, 0], [0, 1], [2, 3]])
    # Hx = [3, -2, 2*3 + 3*(-2)] = [3, -2, 0]
    result = f.residual_of(np.array([[1.0], [1.0], [1.0]]))
    # [1 - 3, 1 - (-2), 1 - 0] = [-2, 3, 1]
    np.testing.assert_allclose(result, np.array([[-2.0], [3.0], [1.0]]))


def test_perfect_measurement_gives_zero_residual():
    f = make_predicted_filter(x=[[4], [0.5]], F=[[1, 2], [0, 1]], H=[[2, 4]])
    # predicted x = [4 + 2*0.5, 0.5] = [5, 0.5]; Hx = 2*5 + 4*0.5 = 12
    result = f.residual_of(np.array([[12.0]]))
    # 12 - 12 = 0
    np.testing.assert_allclose(result, np.array([[0.0]]), atol=1e-12)


@pytest.mark.parametrize("z, expected", [
    (0.0, -5.0),     # 0 - 5 = -5
    (-3.0, -8.0),    # -3 - 5 = -8
    (5.5, 0.5),      # 5.5 - 5 = 0.5
    (1e6, 999995.0)  # 1000000 - 5 = 999995
])
def test_residual_for_various_measurements(z, expected):
    f = make_predicted_filter(x=[[5], [1]], F=np.eye(2), H=[[1, 0]])
    # Hx = 1*5 + 0*1 = 5
    np.testing.assert_allclose(
        f.residual_of(np.array([[z]])), np.array([[expected]]))


def test_residual_does_not_depend_on_covariances():
    f = make_predicted_filter(x=[[2], [3]], F=np.eye(2), H=[[1, 1]])
    f.P = np.array([[100.0, 2.0], [2.0, 50.0]])
    f.R = np.array([[25.0]])
    # Hx = 2 + 3 = 5; 9 - 5 = 4
    np.testing.assert_allclose(
        f.residual_of(np.array([[9.0]])), np.array([[4.0]]))


def test_residual_matches_update_step_residual():
    f = make_predicted_filter(x=[[1], [2]], F=[[1, 1], [0, 1]], H=[[1, 0]])
    z = np.array([[10.0]])
    result = f.residual_of(z)
    f.update(z)
    # predicted x = [1 + 2, 2] = [3, 2]; residual = 10 - 3 = 7
    np.testing.assert_allclose(result, np.array([[7.0]]))
    np.testing.assert_allclose(f.y, np.array([[7.0]]))


def test_residual_of_does_not_alter_filter_after_predict():
    f = make_predicted_filter(x=[[1], [2]], F=[[1, 1], [0, 1]], H=[[1, 0]])
    before = snapshot(f)
    f.residual_of(np.array([[42.0]]))
    assert_unchanged(f, before)


def test_residual_of_does_not_alter_filter_after_update():
    f = make_predicted_filter(x=[[1], [2]], F=[[1, 1], [0, 1]], H=[[1, 0]])
    f.update(np.array([[4.0]]))
    before = snapshot(f)
    f.residual_of(np.array([[-17.0]]))
    assert_unchanged(f, before)


def test_residual_of_does_not_modify_measurement():
    f = make_predicted_filter(x=[[1], [2]], F=np.eye(2), H=np.eye(2))
    z = np.array([[3.0], [7.0]])
    f.residual_of(z)
    np.testing.assert_array_equal(z, np.array([[3.0], [7.0]]))


def test_repeated_calls_give_same_result():
    f = make_predicted_filter(x=[[1], [2]], F=np.eye(2), H=np.eye(2))
    z = np.array([[3.0], [7.0]])
    first = np.array(f.residual_of(z), copy=True)
    second = f.residual_of(z)
    # [3 - 1, 7 - 2] = [2, 5]
    np.testing.assert_allclose(first, np.array([[2.0], [5.0]]))
    np.testing.assert_allclose(second, np.array([[2.0], [5.0]]))


# NOT SETTLED: residual_of does not say which state estimate it uses, and x and x_prior differ after update() or direct assignment to x; should the residual be taken against the current x or the prior?
# NOT SETTLED: the shape of z is not stated, and a 1-D z with a column state could give a (dim_z,) residual or broadcast to a matrix; should 1-D z be accepted, and what shape should be returned?
