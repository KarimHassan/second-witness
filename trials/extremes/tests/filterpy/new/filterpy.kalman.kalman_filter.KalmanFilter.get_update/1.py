import numpy as np
import pytest

from filterpy.kalman.kalman_filter import KalmanFilter

RTOL = 1e-6


def make_2d(s=1.0):
    """Position/velocity filter measuring position, expressed in units scaled by s."""
    f = KalmanFilter(dim_x=2, dim_z=1)
    f.x = np.array([[1.0], [2.0]]) * s
    f.P = np.array([[4.0, 2.0], [2.0, 3.0]]) * s**2
    f.H = np.array([[1.0, 0.0]])
    f.R = np.array([[1.0]]) * s**2
    return f


def make_two_measurements():
    f = KalmanFilter(dim_x=2, dim_z=2)
    f.x = np.array([[1.0], [2.0]])
    f.P = np.diag([4.0, 9.0])
    f.H = np.eye(2)
    f.R = np.diag([1.0, 3.0])
    return f


def check(result, x_expected, P_expected):
    x, P = result
    np.testing.assert_allclose(x, x_expected, rtol=RTOL)
    np.testing.assert_allclose(P, P_expected, rtol=RTOL)


def test_scalar_filter_with_scalar_measurement():
    f = KalmanFilter(dim_x=1, dim_z=1)
    f.x = np.array([[10.0]])
    f.P = np.array([[4.0]])
    f.H = np.array([[1.0]])
    f.R = np.array([[1.0]])
    # S = 4 + 1 = 5, K = 4/5 = 0.8
    # x = 10 + 0.8*(12 - 10) = 11.6
    # P = (1 - 0.8)*4 = 0.8
    check(f.get_update(12.0), [[11.6]], [[0.8]])


def test_position_velocity_update():
    f = make_2d()
    # y = 3 - 1 = 2, S = 4 + 1 = 5, K = [4/5, 2/5] = [0.8, 0.4]
    # x = [1 + 0.8*2, 2 + 0.4*2] = [2.6, 2.8]
    # P = P - K S K' = [[4-3.2, 2-1.6], [2-1.6, 3-0.8]]
    x, P = f.get_update(3.0)
    assert x.shape == (2, 1)
    assert P.shape == (2, 2)
    check((x, P), [[2.6], [2.8]], [[0.8, 0.4], [0.4, 2.2]])


@pytest.mark.parametrize(
    "z",
    [[[6.0], [6.0]], np.array([[6.0], [6.0]]), np.array([6.0, 6.0]), [6.0, 6.0]],
)
def test_two_dimensional_measurement_forms(z):
    f = make_two_measurements()
    # K = diag(4/(4+1), 9/(9+3)) = diag(0.8, 0.75)
    # x = [1 + 0.8*5, 2 + 0.75*4] = [5, 5]
    # P = diag((1-0.8)*4, (1-0.75)*9) = diag(0.8, 2.25)
    x, P = f.get_update(z)
    assert x.shape == (2, 1)
    check((x, P), [[5.0], [5.0]], [[0.8, 0.0], [0.0, 2.25]])


def test_one_dimensional_state():
    f = make_2d()
    f.x = np.array([1.0, 2.0])
    # same arithmetic as the position/velocity update: x = [2.6, 2.8]
    x, P = f.get_update(3.0)
    assert np.size(x) == 2
    np.testing.assert_allclose(np.ravel(x), [2.6, 2.8], rtol=RTOL)
    np.testing.assert_allclose(P, [[0.8, 0.4], [0.4, 2.2]], rtol=RTOL)


def test_filter_state_is_not_altered():
    f = make_2d()
    f.predict()
    names = ["x", "P", "x_prior", "P_prior", "x_post", "P_post", "F", "Q", "H", "R"]
    before = {name: np.array(getattr(f, name), copy=True) for name in names}
    f.get_update(3.0)
    for name in names:
        np.testing.assert_array_equal(getattr(f, name), before[name], err_msg=name)


def test_matches_hand_calculation_after_predict():
    f = make_2d()
    f.F = np.array([[1.0, 1.0], [0.0, 1.0]])
    f.Q = np.zeros((2, 2))
    f.predict()
    # x = F x = [1+2, 2] = [3, 2]
    # P = F P F' = [[4+2+2+3, 2+3], [2+3, 3]] = [[11, 5], [5, 3]]
    # y = 15 - 3 = 12, S = 11 + 1 = 12, K = [11/12, 5/12]
    # x = [3 + 11, 2 + 5] = [14, 7]
    # P = [[11 - 121/12, 5 - 55/12], [5 - 55/12, 3 - 25/12]]
    check(
        f.get_update(15.0),
        [[14.0], [7.0]],
        [[11 / 12, 5 / 12], [5 / 12, 11 / 12]],
    )


@pytest.mark.parametrize("s", [1e-11, 1e11])
def test_very_small_and_very_large_units(s):
    f = make_2d(s)
    # base result x = [2.6, 2.8], P = [[0.8, 0.4], [0.4, 2.2]]
    # x and z scale by s; P and R scale by s**2
    check(
        f.get_update(3.0 * s),
        np.array([[2.6], [2.8]]) * s,
        np.array([[0.8, 0.4], [0.4, 2.2]]) * s**2,
    )


def test_second_call_with_new_measurement():
    f = make_2d()
    f.get_update(3.0)
    # y = 11 - 1 = 10, K = [0.8, 0.4]
    # x = [1 + 8, 2 + 4] = [9, 6]; P does not depend on z
    check(f.get_update(11.0), [[9.0], [6.0]], [[0.8, 0.4], [0.4, 2.2]])


def test_second_call_after_changing_R():
    f = make_2d()
    f.get_update(3.0)
    f.R = np.array([[4.0]])
    # S = 4 + 4 = 8, K = [0.5, 0.25]
    # x = [1 + 1, 2 + 0.5] = [2, 2.5]
    # P = [[4 - 0.25*8, 2 - 0.125*8], [2 - 0.125*8, 3 - 0.0625*8]]
    check(f.get_update(3.0), [[2.0], [2.5]], [[2.0, 1.0], [1.0, 2.5]])


def test_second_call_after_changing_H():
    f = make_2d()
    f.get_update(3.0)
    f.H = np.array([[0.0, 1.0]])
    # y = 3 - 2 = 1, S = 3 + 1 = 4, K = [2/4, 3/4]
    # x = [1 + 0.5, 2 + 0.75] = [1.5, 2.75]
    # P = [[4 - 0.25*4, 2 - 0.375*4], [2 - 0.375*4, 3 - 0.5625*4]]
    check(f.get_update(3.0), [[1.5], [2.75]], [[3.0, 0.5], [0.5, 0.75]])


def test_second_call_after_changing_x_and_P():
    f = make_2d()
    f.get_update(3.0)
    f.x = np.array([[0.0], [0.0]])
    f.P = np.array([[9.0, 0.0], [0.0, 5.0]])
    # y = 3, S = 9 + 1 = 10, K = [0.9, 0]
    # x = [2.7, 0]
    # P = [[9 - 0.81*10, 0], [0, 5]] = [[0.9, 0], [0, 5]]
    check(f.get_update(3.0), [[2.7], [0.0]], [[0.9, 0.0], [0.0, 5.0]])


# LOOKS WRONG: the example says R can be the scalar 5 and then says "this must be a 2 dimensional array", I would expect one rule or an explicit note that scalars are allowed, because the two statements conflict.
# LOOKS WRONG: compute_log_likelihood (default True) is listed as a constructor parameter, I would expect it to be absent or in the signature, because __init__ takes only dim_x and dim_z.
# NOT SETTLED: x is documented as (dim_x, 1) but a one-dimensional x is also recommended; should get_update then return x with shape (dim_x,) or (dim_x, 1)?
