import numpy as np
import pytest

from filterpy.kalman.kalman_filter import update


def scalar(value):
    """Extract the single element of a scalar or one-element array."""
    return np.asarray(value).item()


def check(actual, expected):
    """Compare both shape and values."""
    expected = np.asarray(expected, dtype=float)
    assert np.shape(actual) == expected.shape
    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-12)


def test_univariate_documented_example():
    x, P = update(1.0, 2.0, 1.0, 1.0, 1.0)
    # y = 1 - 1*1 = 0; S = 1*2*1 + 1 = 3; K = 2*1/3 = 2/3
    # x = 1 + (2/3)*0 = 1
    assert x == pytest.approx(1.0)
    # P = (1 - (2/3)*1) * 2 = 2/3
    assert P == pytest.approx(2.0 / 3.0)


def test_univariate_floats_return_floats():
    x, P = update(2.0, 3.0, 10.0, 4.0, 2.0)
    assert isinstance(x, float)
    assert isinstance(P, float)
    # y = 10 - 2*2 = 6; S = 2*3*2 + 4 = 16; K = 3*2/16 = 0.375
    # x = 2 + 0.375*6 = 4.25
    assert x == pytest.approx(4.25)
    # P = (1 - 0.375*2) * 3 = 0.75
    assert P == pytest.approx(0.75)


def test_univariate_default_H_is_one():
    x, P = update(10.0, 4.0, 14.0, 4.0)
    # y = 14 - 10 = 4; S = 4 + 4 = 8; K = 4/8 = 0.5
    # x = 10 + 0.5*4 = 12
    assert scalar(x) == pytest.approx(12.0)
    # P = (1 - 0.5) * 4 = 2
    assert scalar(P) == pytest.approx(2.0)


def test_univariate_return_all():
    result = update(2.0, 3.0, 10.0, 4.0, 2.0, return_all=True)
    assert len(result) == 6
    x, P, y, K, S, log_likelihood = result
    # x = 2 + 0.375*6 = 4.25
    assert scalar(x) == pytest.approx(4.25)
    # P = (1 - 0.375*2) * 3 = 0.75
    assert scalar(P) == pytest.approx(0.75)
    # y = 10 - 2*2 = 6
    assert scalar(y) == pytest.approx(6.0)
    # K = 3*2/16 = 0.375
    assert scalar(K) == pytest.approx(0.375)
    # S = 2*3*2 + 4 = 16
    assert scalar(S) == pytest.approx(16.0)
    assert np.isfinite(scalar(log_likelihood))


def test_return_all_false_returns_only_x_and_P():
    result = update(1.0, 2.0, 1.0, 1.0, 1.0, return_all=False)
    assert len(result) == 2


def test_none_measurement_univariate_changes_nothing():
    x, P = update(3.0, 5.0, None, 1.0, 1.0)
    assert x == 3.0
    assert P == 5.0


def test_none_measurement_multivariate_changes_nothing():
    x0 = np.array([[1.0], [2.0]])
    P0 = np.array([[4.0, 1.0], [1.0, 3.0]])
    x, P = update(x0.copy(), P0.copy(), None, np.array([[2.0]]),
                  np.array([[1.0, 0.0]]))
    check(x, x0)
    check(P, P0)


@pytest.mark.parametrize("z", [5.0, [5.0], np.array([5.0]), np.array([[5.0]])])
def test_partial_observation_accepts_z_forms(z):
    x0 = np.array([[1.0], [2.0]])
    P0 = np.array([[4.0, 1.0], [1.0, 3.0]])
    R = np.array([[2.0]])
    H = np.array([[1.0, 0.0]])
    x, P = update(x0, P0, z, R, H)
    # y = 5 - 1 = 4; S = 4 + 2 = 6; K = [4, 1]/6
    # x = [1 + 4*4/6, 2 + 1*4/6] = [11/3, 8/3]
    check(x, [[11.0 / 3.0], [8.0 / 3.0]])
    # P - K*[4, 1] = [[4-16/6, 1-4/6], [1-4/6, 3-1/6]]
    check(P, [[4.0 / 3.0, 1.0 / 3.0], [1.0 / 3.0, 17.0 / 6.0]])


def test_partial_observation_return_all():
    x0 = np.array([[1.0], [2.0]])
    P0 = np.array([[4.0, 1.0], [1.0, 3.0]])
    result = update(x0, P0, 5.0, np.array([[2.0]]), np.array([[1.0, 0.0]]),
                    return_all=True)
    x, P, y, K, S, log_likelihood = result
    # x = [1 + 4*4/6, 2 + 1*4/6]
    check(x, [[11.0 / 3.0], [8.0 / 3.0]])
    # P = [[4-16/6, 1-4/6], [1-4/6, 3-1/6]]
    check(P, [[4.0 / 3.0, 1.0 / 3.0], [1.0 / 3.0, 17.0 / 6.0]])
    # y = 5 - 1 = 4
    assert scalar(y) == pytest.approx(4.0)
    # K = [4, 1]/6
    check(K, [[2.0 / 3.0], [1.0 / 6.0]])
    # S = 4 + 2 = 6
    assert scalar(S) == pytest.approx(6.0)
    assert np.isfinite(scalar(log_likelihood))


@pytest.mark.parametrize("z", [[1.0, 0.0], np.array([[1.0], [0.0]])])
def test_correlated_two_dimensional_measurement(z):
    x0 = np.array([[0.0], [0.0]])
    P0 = np.array([[2.0, 1.0], [1.0, 2.0]])
    result = update(x0, P0, z, np.eye(2), np.eye(2), return_all=True)
    x, P, y, K, S, _ = result
    # y = [1, 0] - [0, 0]
    check(y, [[1.0], [0.0]])
    # S = P + I
    check(S, [[3.0, 1.0], [1.0, 3.0]])
    # inv(S) = [[3, -1], [-1, 3]]/8; K = P inv(S) = [[5, 1], [1, 5]]/8
    check(K, [[0.625, 0.125], [0.125, 0.625]])
    # x = K y = first column of K
    check(x, [[0.625], [0.125]])
    # P = (I - K) P = [[5, 1], [1, 5]]/8
    check(P, [[0.625, 0.125], [0.125, 0.625]])


def test_multivariate_default_H():
    x0 = np.array([[1.0], [2.0]])
    P0 = np.diag([4.0, 9.0])
    R = np.diag([1.0, 3.0])
    x, P = update(x0, P0, np.array([[3.0], [6.0]]), R)
    # H = 1 (identity); y = [2, 4]; S = diag(5, 12); K = diag(0.8, 0.75)
    # x = [1 + 0.8*2, 2 + 0.75*4] = [2.6, 5]
    check(x, [[2.6], [5.0]])
    # P = diag((1-0.8)*4, (1-0.75)*9) = diag(0.8, 2.25)
    check(P, np.diag([0.8, 2.25]))


# LOOKS WRONG: H is documented as numpy.array(dim_x, dim_x), expected (dim_z, dim_x), because H maps the state into measurement space and z, R have size dim_z.
# LOOKS WRONG: The Returns section types x and P as numpy.array, expected "numpy.array or float", because the description says float inputs return floats.
# LOOKS WRONG: The example "update(x, P, 1" is cut off, expected a complete call including R, because it cannot be run as written.
# NOT SETTLED: log_likelihood has no formula (tested only as finite); is it the log of the Gaussian density N(y; 0, S), including the normalising constant?
# NOT SETTLED: A float R with dim_z > 1 could mean R times the identity or R added to every element of S; which is intended?
