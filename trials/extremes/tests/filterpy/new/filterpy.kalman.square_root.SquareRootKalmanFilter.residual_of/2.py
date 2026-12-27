import numpy as np
import pytest

from filterpy.kalman.square_root import SquareRootKalmanFilter


H0 = np.array([[1.0, 2.0, 0.0],
               [0.0, -1.0, 3.0]])


def column(*values):
    return np.array(values, dtype=float).reshape(-1, 1)


def set_state(f, x):
    """Set the state and predict with F = I and u = 0, so x and x_prior agree."""
    f.x = x.copy()
    f.F = np.eye(f.x.shape[0])
    f.predict()


def make_filter(x, H=H0):
    f = SquareRootKalmanFilter(dim_x=3, dim_z=2)
    f.H = H.copy()
    set_state(f, x)
    return f


def check(got, expected):
    assert np.shape(got) == expected.shape
    np.testing.assert_allclose(got, expected, rtol=1e-6, atol=0)


def test_residual_is_measurement_minus_predicted_measurement():
    f = make_filter(column(2, 3, 4))
    # H x = [1*2 + 2*3 + 0*4, 0*2 - 1*3 + 3*4] = [8, 9]
    # z - H x = [10 - 8, 4 - 9] = [2, -5]
    check(f.residual_of(column(10, 4)), column(2, -5))


def test_residual_uses_state_propagated_by_predict():
    f = SquareRootKalmanFilter(dim_x=2, dim_z=1)
    f.x = column(1, 2)
    f.F = np.array([[1.0, 1.0], [0.0, 1.0]])
    f.H = np.array([[1.0, 0.0]])
    f.predict()
    # F x = [1 + 2, 2] = [3, 2]; H F x = 3; z - 3 = 10 - 3 = 7
    check(f.residual_of(column(10)), column(7))


@pytest.mark.parametrize("scale", [1e-12, 1e12])
def test_residual_with_state_and_measurement_in_other_units(scale):
    f = make_filter(column(2, 3, 4) * scale)
    # H x = [8, 9] * scale
    # z - H x = [10 - 8, 4 - 9] * scale = [2, -5] * scale
    check(f.residual_of(column(10, 4) * scale), column(2, -5) * scale)


@pytest.mark.parametrize("scale", [1e-12, 1e12])
def test_residual_with_scaled_measurement_function(scale):
    f = make_filter(column(2, 3, 4), H=H0 * scale)
    # H x = [8, 9] * scale
    # z - H x = [10 - 8, 4 - 9] * scale = [2, -5] * scale
    check(f.residual_of(column(10, 4) * scale), column(2, -5) * scale)


def test_second_call_with_new_measurement():
    f = make_filter(column(2, 3, 4))
    # [10 - 8, 4 - 9] = [2, -5]
    check(f.residual_of(column(10, 4)), column(2, -5))
    # [1 - 8, 20 - 9] = [-7, 11]
    check(f.residual_of(column(1, 20)), column(-7, 11))


def test_second_call_after_changing_H():
    f = make_filter(column(2, 3, 4))
    # [10 - 8, 5 - 9] = [2, -4]
    check(f.residual_of(column(10, 5)), column(2, -4))
    f.H = np.array([[2.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    # H x = [2*2, 4] = [4, 4]; z - H x = [10 - 4, 5 - 4] = [6, 1]
    check(f.residual_of(column(10, 5)), column(6, 1))


def test_second_call_after_changing_state():
    f = make_filter(column(2, 3, 4))
    # [10 - 8, 4 - 9] = [2, -5]
    check(f.residual_of(column(10, 4)), column(2, -5))
    set_state(f, column(1, 1, 1))
    # H x = [1 + 2, -1 + 3] = [3, 2]; z - H x = [10 - 3, 4 - 2] = [7, 2]
    check(f.residual_of(column(10, 4)), column(7, 2))


def test_residual_does_not_alter_filter_or_input():
    f = make_filter(column(2, 3, 4))
    f.update(column(9, 8))
    set_state(f, f.x)
    names = ["x", "P", "x_prior", "P_prior", "x_post", "P_post",
             "F", "H", "Q", "R", "K", "y"]
    before = {name: np.copy(getattr(f, name)) for name in names}
    z = column(10, 4)

    f.residual_of(z)

    for name in names:
        np.testing.assert_array_equal(getattr(f, name), before[name], err_msg=name)
    np.testing.assert_array_equal(z, column(10, 4))


# NOT SETTLED: after update() and before the next predict(), x (posterior) and x_prior differ; should residual_of subtract H x or H x_prior?
