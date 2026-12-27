import numpy as np
import pytest

from filterpy.kalman.kalman_filter import KalmanFilter


def make_filter(scale=1.0, alpha=None):
    """Position-velocity filter, with the state and measurement units scaled."""
    f = KalmanFilter(dim_x=2, dim_z=1)
    f.x = np.array([[1.0], [2.0]]) * scale
    f.F = np.array([[1.0, 1.0], [0.0, 1.0]])
    f.H = np.array([[1.0, 0.0]])
    f.P = np.diag([4.0, 1.0]) * scale**2
    f.Q = np.diag([1.0, 1.0]) * scale**2
    f.R = np.array([[2.0]]) * scale**2
    if alpha is not None:
        f.alpha = alpha
    return f


def step(f, scale=1.0):
    f.predict()
    f.update(np.array([[5.0]]) * scale)


def assert_normal_kalman_result(f, scale=1.0):
    # x_prior = F x = [1+2, 2] = [3, 2]
    # P_prior = F P F' + Q = [[4+1, 1], [1, 1]] + I = [[6, 1], [1, 2]]
    # S = 6 + 2 = 8;  K = [6/8, 1/8] = [0.75, 0.125];  y = 5 - 3 = 2
    # x = [3 + 0.75*2, 2 + 0.125*2] = [4.5, 2.25]
    # P = P_prior - K H P_prior
    #   = [[6 - 0.75*6, 1 - 0.75*1], [1 - 0.125*6, 2 - 0.125*1]]
    #   = [[1.5, 0.25], [0.25, 1.875]]
    np.testing.assert_allclose(
        f.x, np.array([[4.5], [2.25]]) * scale, rtol=1e-6)
    np.testing.assert_allclose(
        f.P, np.array([[1.5, 0.25], [0.25, 1.875]]) * scale**2, rtol=1e-6)


def test_new_filter_has_alpha_one():
    # a new filter is a normal Kalman filter, which is alpha = 1.0
    f = KalmanFilter(dim_x=2, dim_z=1)
    assert f.alpha == pytest.approx(1.0, rel=1e-12)


@pytest.mark.parametrize("value", [1.0, 1.01, 1.02, 1.1])
def test_alpha_reads_back_what_was_set(value):
    f = KalmanFilter(dim_x=2, dim_z=1)
    f.alpha = value
    assert f.alpha == pytest.approx(value, rel=1e-12)


def test_alpha_can_be_changed_and_read_again():
    f = KalmanFilter(dim_x=2, dim_z=1)
    f.alpha = 1.05
    assert f.alpha == pytest.approx(1.05, rel=1e-12)
    f.alpha = 1.02
    assert f.alpha == pytest.approx(1.02, rel=1e-12)


@pytest.mark.parametrize("scale", [1.0, 1e-12, 1e12])
def test_alpha_one_is_the_normal_kalman_filter(scale):
    # scale 1e-12 gives P near 1e-24; scale 1e12 gives P near 1e24
    f = make_filter(scale=scale, alpha=1.0)
    step(f, scale)
    assert_normal_kalman_result(f, scale)


@pytest.mark.parametrize("scale", [1e-12, 1e12])
def test_fading_filter_does_not_depend_on_units(scale):
    base = make_filter(alpha=1.02)
    step(base)
    scaled = make_filter(scale=scale, alpha=1.02)
    step(scaled, scale)
    # x carries one power of the unit, P carries two
    np.testing.assert_allclose(scaled.x, base.x * scale, rtol=1e-6)
    np.testing.assert_allclose(scaled.P, base.P * scale**2, rtol=1e-6)


def influence_of_first_measurement(alpha):
    """Change in the final estimate per unit change in the first measurement."""
    finals = []
    for first in (0.0, 1.0):
        f = KalmanFilter(dim_x=1, dim_z=1)
        f.x = np.array([[0.0]])
        f.F = np.array([[1.0]])
        f.H = np.array([[1.0]])
        f.P = np.array([[1.0]])
        f.Q = np.array([[1.0]])
        f.R = np.array([[1.0]])
        f.alpha = alpha
        for z in (first, 0.0, 0.0):
            f.predict()
            f.update(np.array([[z]]))
        finals.append(f.x[0, 0])
    return finals[1] - finals[0]


def test_alpha_above_one_reduces_influence_of_old_measurements():
    normal = influence_of_first_measurement(1.0)
    fading = influence_of_first_measurement(1.1)
    # alpha = 1: gains are 2/3, 5/8, 13/21
    # influence = (2/3) * (1 - 5/8) * (1 - 13/21) = 2/21
    assert normal == pytest.approx(2.0 / 21.0, rel=1e-6)
    assert 0.0 < fading < normal


def test_changing_alpha_on_used_filter_matches_new_filter():
    reused = make_filter(alpha=1.0)
    step(reused)
    assert_normal_kalman_result(reused)

    reused.x = np.array([[1.0], [2.0]])
    reused.P = np.diag([4.0, 1.0])
    reused.alpha = 1.02
    step(reused)

    fresh = make_filter(alpha=1.02)
    step(fresh)
    np.testing.assert_allclose(reused.x, fresh.x, rtol=1e-9)
    np.testing.assert_allclose(reused.P, fresh.P, rtol=1e-9)


def test_restoring_alpha_to_one_gives_normal_filter_again():
    f = make_filter(alpha=1.1)
    step(f)

    f.x = np.array([[1.0], [2.0]])
    f.P = np.diag([4.0, 1.0])
    f.alpha = 1.0
    step(f)
    assert_normal_kalman_result(f)


# NOT SETTLED: The documentation gives no formula for fading memory. Does alpha or alpha squared multiply F P F' in the predicted covariance, and is Q left unscaled?
