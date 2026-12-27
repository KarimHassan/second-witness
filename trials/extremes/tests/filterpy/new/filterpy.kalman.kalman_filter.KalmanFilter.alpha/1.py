import numpy as np
import pytest

from filterpy.kalman.kalman_filter import KalmanFilter


def make_filter(alpha, scale=1.0):
    """Two-state filter. `scale` changes the units of the state and measurement."""
    f = KalmanFilter(dim_x=2, dim_z=1)
    f.x = np.array([[2.0], [3.0]]) * scale
    f.F = np.array([[1.0, 1.0], [0.0, 1.0]])
    f.H = np.array([[1.0, 0.0]])
    f.P = np.diag([4.0, 9.0]) * scale**2
    f.Q = np.diag([1.0, 2.0]) * scale**2
    f.R = np.array([[6.0]]) * scale**2
    f.alpha = alpha
    return f


def run_scalar(alpha, zs):
    """Constant-state scalar filter, returns the final estimate."""
    f = KalmanFilter(dim_x=1, dim_z=1)
    f.x = np.array([[0.0]])
    f.F = np.array([[1.0]])
    f.H = np.array([[1.0]])
    f.P = np.array([[100.0]])
    f.Q = np.array([[0.0]])
    f.R = np.array([[1.0]])
    f.alpha = alpha
    for z in zs:
        f.predict()
        f.update(z)
    return f.x[0, 0]


@pytest.mark.parametrize("value", [1.0, 1.02, 1.5, 2.0])
def test_alpha_reads_back_the_value_set(value):
    f = KalmanFilter(dim_x=2, dim_z=1)
    f.alpha = value
    # the setting read back is the setting assigned
    np.testing.assert_allclose(f.alpha, value, rtol=1e-12)


def test_alpha_second_assignment_replaces_first():
    f = KalmanFilter(dim_x=2, dim_z=1)
    f.alpha = 1.5
    np.testing.assert_allclose(f.alpha, 1.5, rtol=1e-12)  # first value
    f.alpha = 1.02
    np.testing.assert_allclose(f.alpha, 1.02, rtol=1e-12)  # second value


@pytest.mark.parametrize("scale", [1.0, 1e-12, 1e12])
def test_alpha_one_gives_normal_kalman_filter(scale):
    f = make_filter(1.0, scale)

    f.predict()
    # F x = [2 + 3, 3] = [5, 3]
    np.testing.assert_allclose(f.x, np.array([[5.0], [3.0]]) * scale, rtol=1e-6)
    # F P F' = [[4 + 9, 9], [9, 9]]; adding Q gives [[14, 9], [9, 11]]
    np.testing.assert_allclose(
        f.P, np.array([[14.0, 9.0], [9.0, 11.0]]) * scale**2, rtol=1e-6)

    f.update(15.0 * scale)
    # y = 15 - 5 = 10; S = 14 + 6 = 20; K = [14/20, 9/20] = [0.7, 0.45]
    # x = [5 + 0.7*10, 3 + 0.45*10] = [12, 7.5]
    np.testing.assert_allclose(f.x, np.array([[12.0], [7.5]]) * scale, rtol=1e-6)
    # P - K S K' = [[14 - 9.8, 9 - 6.3], [9 - 6.3, 11 - 4.05]]
    np.testing.assert_allclose(
        f.P, np.array([[4.2, 2.7], [2.7, 6.95]]) * scale**2, rtol=1e-6)


def test_alpha_above_one_follows_recent_measurement_more():
    zs = [0.0] * 10 + [10.0]
    # less weight on the ten old zeros leaves the estimate nearer to 10
    assert run_scalar(1.1, zs) > run_scalar(1.0, zs)


def test_alpha_above_one_reduces_influence_of_old_measurement():
    base = [0.0] * 10
    changed = [10.0] + [0.0] * 9
    # effect of changing the oldest measurement on the final estimate
    normal = abs(run_scalar(1.0, changed) - run_scalar(1.0, base))
    fading = abs(run_scalar(1.1, changed) - run_scalar(1.1, base))
    assert fading < normal


@pytest.mark.parametrize("first, second", [(1.0, 1.5), (1.5, 1.0)])
def test_alpha_changed_between_predictions_matches_new_filter(first, second):
    used = make_filter(first)
    used.predict()

    # reset the state so only the alpha setting differs from a new filter
    used.x = np.array([[2.0], [3.0]])
    used.P = np.diag([4.0, 9.0])
    used.alpha = second
    used.predict()

    new = make_filter(second)
    new.predict()

    # same inputs and same setting must give the same prior
    np.testing.assert_allclose(used.x, new.x, rtol=1e-12)
    np.testing.assert_allclose(used.P, new.P, rtol=1e-12)


# LOOKS WRONG: `compute_log_likelihood : bool (default = True)` is listed as a parameter, but I would expect it to be absent or in the signature, because `__init__(self, dim_x, dim_z)` does not accept it.
# LOOKS WRONG: the example says `f.R = 5` may be used and then "Note that this must be a 2 dimensional array"; I would expect one rule, because a scalar is not a 2 dimensional array.

# NOT SETTLED: the alpha documentation gives no formula; does alpha or alpha squared multiply F P F' in the prior covariance, as the cited Dan Simon formulation should be stated here?
