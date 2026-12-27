import numpy as np
import pytest

from filterpy.kalman.fading_memory import FadingKalmanFilter


def make_filter(x, H, F=None, alpha=1.01):
    """Build a filter and predict once, so the current state equals the prior."""
    x = np.array(x, dtype=float).reshape(-1, 1)
    H = np.array(H, dtype=float)
    dim_z, dim_x = H.shape
    f = FadingKalmanFilter(alpha=alpha, dim_x=dim_x, dim_z=dim_z)
    f.x = x
    f.H = H
    f.F = np.eye(dim_x) if F is None else np.array(F, dtype=float)
    f.predict()
    return f


def column(*values):
    return np.array(values, dtype=float).reshape(-1, 1)


def check(got, expected):
    got = np.asarray(got)
    assert got.shape == expected.shape
    np.testing.assert_allclose(got, expected, rtol=1e-6, atol=0)


def test_scalar_residual():
    f = make_filter(x=[3], H=[[2]])
    # y = z - Hx = 10 - 2*3 = 4
    check(f.residual_of(column(10)), column(4))


def test_negative_residual():
    f = make_filter(x=[5], H=[[1]])
    # y = 2 - 1*5 = -3
    check(f.residual_of(column(2)), column(-3))


def test_multidimensional_residual():
    f = make_filter(x=[1, 2, 3], H=[[1, 0, 2], [0, 3, -1]])
    # Hx = [1*1 + 0*2 + 2*3, 0*1 + 3*2 - 1*3] = [7, 3]
    # y = [10 - 7, -4 - 3] = [3, -7]
    check(f.residual_of(column(10, -4)), column(3, -7))


def test_residual_uses_predicted_state():
    f = make_filter(x=[1, 2], H=[[1, 0]], F=[[1, 1], [0, 1]])
    # predicted x = [1 + 2, 2] = [3, 2]; Hx = 3; y = 10 - 3 = 7
    check(f.residual_of(column(10)), column(7))


@pytest.mark.parametrize("alpha", [1.0, 1.01, 2.0])
def test_residual_independent_of_alpha(alpha):
    f = make_filter(x=[4], H=[[1]], alpha=alpha)
    # y = 9 - 4 = 5
    check(f.residual_of(column(9)), column(5))


def test_very_small_values():
    f = make_filter(x=[1e-12, 2e-12], H=[[1, 0], [0, 1]])
    # y = [5e-12 - 1e-12, 7e-12 - 2e-12] = [4e-12, 5e-12]
    check(f.residual_of(column(5e-12, 7e-12)), column(4e-12, 5e-12))


def test_very_large_values():
    f = make_filter(x=[1e12, 2e12], H=[[1, 0], [0, 1]])
    # y = [5e12 - 1e12, 7e12 - 2e12] = [4e12, 5e12]
    check(f.residual_of(column(5e12, 7e12)), column(4e12, 5e12))


def test_small_measurement_matrix():
    f = make_filter(x=[3], H=[[1e-12]])
    # y = 8e-12 - 1e-12*3 = 5e-12
    check(f.residual_of(column(8e-12)), column(5e-12))


def test_large_measurement_matrix():
    f = make_filter(x=[3], H=[[1e12]])
    # y = 8e12 - 1e12*3 = 5e12
    check(f.residual_of(column(8e12)), column(5e12))


def test_second_call_with_new_measurement():
    f = make_filter(x=[3], H=[[2]])
    # y = 10 - 2*3 = 4
    check(f.residual_of(column(10)), column(4))
    # y = 1 - 2*3 = -5
    check(f.residual_of(column(1)), column(-5))


def test_second_call_after_changing_H():
    f = make_filter(x=[3], H=[[2]])
    # y = 10 - 2*3 = 4
    check(f.residual_of(column(10)), column(4))
    f.H = np.array([[5.0]])
    # y = 10 - 5*3 = -5
    check(f.residual_of(column(10)), column(-5))


def test_second_call_after_changing_state():
    f = make_filter(x=[3], H=[[2]])
    # y = 10 - 2*3 = 4
    check(f.residual_of(column(10)), column(4))
    f.x = column(1)
    f.predict()
    # y = 10 - 2*1 = 8
    check(f.residual_of(column(10)), column(8))


def test_does_not_alter_filter_state():
    f = make_filter(x=[1, 2], H=[[1, 0]], F=[[1, 1], [0, 1]])
    names = ["x", "P", "x_prior", "P_prior", "x_post", "P_post",
             "F", "H", "Q", "R", "K", "y", "S"]
    before = {name: np.array(getattr(f, name), copy=True) for name in names}
    z = column(10)
    f.residual_of(z)
    for name in names:
        np.testing.assert_array_equal(getattr(f, name), before[name])
    np.testing.assert_array_equal(z, column(10))


# LOOKS WRONG: "S : Inverse system uncertainty" repeats the name S used for "System uncertainty", I would expect the second entry to be SI, because one attribute cannot be both the matrix and its inverse.

# NOT SETTLED: after update(), should residual_of(z) measure against the posterior x or the prior x_prior? These tests only call it where the two are equal.
