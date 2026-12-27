import numpy as np
import pytest

from filterpy.kalman.fading_memory import FadingKalmanFilter


def column(*values):
    return np.array(values, dtype=float).reshape(-1, 1)


def make_position_velocity_filter(alpha=1.02):
    f = FadingKalmanFilter(alpha=alpha, dim_x=2, dim_z=1)
    f.x = column(2, 3)
    f.F = np.array([[1.0, 1.0], [0.0, 1.0]])
    f.H = np.array([[1.0, 0.0]])
    return f


def test_residual_is_measurement_minus_predicted_measurement():
    f = make_position_velocity_filter()
    f.predict()
    y = f.residual_of(column(7))
    # predicted x = F x = [2 + 3, 3] = [5, 3]; H x = 5; y = 7 - 5 = 2
    assert y.shape == (1, 1)
    np.testing.assert_allclose(y, column(2))


def test_residual_is_negative_when_measurement_is_below_prediction():
    f = make_position_velocity_filter()
    f.predict()
    y = f.residual_of(column(1.5))
    # H x = 5; y = 1.5 - 5 = -3.5
    np.testing.assert_allclose(y, column(-3.5))


def test_residual_is_zero_for_exactly_predicted_measurement():
    f = make_position_velocity_filter()
    f.predict()
    y = f.residual_of(column(5))
    # H x = 5; y = 5 - 5 = 0
    np.testing.assert_allclose(y, column(0), atol=1e-12)


def test_scalar_measurement_for_one_dimensional_sensor():
    f = make_position_velocity_filter()
    f.predict()
    y = f.residual_of(7.0)
    # H x = 5; y = 7 - 5 = 2
    assert np.asarray(y).size == 1
    assert np.asarray(y).item() == pytest.approx(2.0)


def test_two_dimensional_measurement():
    f = FadingKalmanFilter(alpha=1.01, dim_x=4, dim_z=2)
    f.x = column(1, 2, 3, 4)
    f.F = np.array([[1.0, 0.5, 0.0, 0.0],
                    [0.0, 1.0, 0.0, 0.0],
                    [0.0, 0.0, 1.0, 0.5],
                    [0.0, 0.0, 0.0, 1.0]])
    f.H = np.array([[1.0, 0.0, 0.0, 0.0],
                    [0.0, 0.0, 1.0, 0.0]])
    f.predict()
    y = f.residual_of(column(10, -1))
    # F x = [1 + 0.5*2, 2, 3 + 0.5*4, 4] = [2, 2, 5, 4]
    # H x = [2, 5]; y = [10 - 2, -1 - 5] = [8, -6]
    assert y.shape == (2, 1)
    np.testing.assert_allclose(y, column(8, -6))


def test_general_measurement_matrix():
    f = FadingKalmanFilter(alpha=1.05, dim_x=2, dim_z=3)
    f.x = column(4, -2)
    f.F = np.eye(2)
    f.H = np.array([[2.0, -1.0], [0.5, 3.0], [1.0, 1.0]])
    f.predict()
    y = f.residual_of(column(11, 0, -3))
    # H x = [2*4 - 1*(-2), 0.5*4 + 3*(-2), 4 + (-2)] = [10, -4, 2]
    # y = [11 - 10, 0 - (-4), -3 - 2] = [1, 4, -5]
    assert y.shape == (3, 1)
    np.testing.assert_allclose(y, column(1, 4, -5))


def test_residual_reflects_control_input_used_in_predict():
    f = make_position_velocity_filter()
    f.x = column(1, 1)
    f.B = np.array([[0.5], [1.0]])
    f.predict(u=np.array([[2.0]]))
    y = f.residual_of(column(4))
    # F x + B u = [1 + 1, 1] + [0.5*2, 1*2] = [3, 3]; y = 4 - 3 = 1
    np.testing.assert_allclose(y, column(1))


@pytest.mark.parametrize("alpha", [1.0, 1.01, 2.0])
def test_residual_does_not_depend_on_alpha(alpha):
    f = make_position_velocity_filter(alpha=alpha)
    f.predict()
    y = f.residual_of(column(7))
    # alpha discounts past data through the covariance, not the state: 7 - 5 = 2
    np.testing.assert_allclose(y, column(2))


def test_residual_matches_residual_of_following_update():
    f = make_position_velocity_filter()
    f.predict()
    z = column(7)
    y = np.array(f.residual_of(z), copy=True)
    f.update(z)
    # both are z - H x_predicted = 7 - 5 = 2
    np.testing.assert_allclose(y, column(2))
    np.testing.assert_allclose(f.y, column(2))


def test_residual_of_does_not_alter_filter_state():
    f = make_position_velocity_filter()
    f.predict()
    f.update(column(6))
    f.predict()
    names = ["x", "P", "x_prior", "P_prior", "x_post", "P_post",
             "F", "H", "Q", "R", "y", "K", "S", "z"]
    before = {name: np.array(getattr(f, name), copy=True) for name in names}

    f.residual_of(column(100))

    for name in names:
        np.testing.assert_array_equal(getattr(f, name), before[name], err_msg=name)


def test_residual_of_does_not_modify_measurement_and_is_repeatable():
    f = make_position_velocity_filter()
    f.predict()
    z = column(7)
    first = np.array(f.residual_of(z), copy=True)
    second = f.residual_of(z)
    # y = 7 - 5 = 2 on both calls; z stays 7
    np.testing.assert_allclose(first, column(2))
    np.testing.assert_allclose(second, column(2))
    np.testing.assert_array_equal(z, column(7))


# LOOKS WRONG: the attribute `S` is listed twice, the second time as "Inverse system uncertainty"; I would expect that entry to be named `SI`, since one name cannot hold both S and its inverse.

# NOT SETTLED: once `x` has changed without a new `predict()` (after `update()` or manual assignment), should `residual_of` use the current `x` or `x_prior`?
