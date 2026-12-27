import numpy as np
import pytest

from filterpy.hinfinity.hinfinity_filter import HInfinityFilter


X0 = np.array([[2.0], [3.0]])
F = np.array([[1.0, 0.5], [0.0, 1.0]])
B = np.eye(2)
P0 = np.array([[4.0, 1.0], [1.0, 3.0]])
Q0 = np.array([[0.2, 0.0], [0.0, 0.1]])
U = np.array([[0.7], [-0.4]])


def make_filter():
    f = HInfinityFilter(dim_x=2, dim_z=1, gamma=0.5)
    f.x = X0.copy()
    f.F = F.copy()
    f.B = B.copy()
    f.P = P0.copy()
    f.Q = Q0.copy()
    return f


def test_returns_state_vector_with_shape_of_x():
    result = make_filter().get_prediction()

    assert isinstance(result, np.ndarray)
    assert result.shape == (2, 1)  # state vector: dim_x = 2 rows, 1 column, as x


@pytest.mark.parametrize("u", [0, U])
def test_does_not_alter_filter_state(u):
    f = make_filter()

    f.get_prediction(u)

    np.testing.assert_array_equal(f.x, X0)  # unchanged: [2, 3]
    np.testing.assert_array_equal(f.P, P0)  # unchanged: [[4, 1], [1, 3]]
    np.testing.assert_array_equal(f.Q, Q0)  # unchanged: [[0.2, 0], [0, 0.1]]
    np.testing.assert_array_equal(f.F, F)   # unchanged: [[1, 0.5], [0, 1]]
    np.testing.assert_array_equal(f.B, B)   # unchanged: identity


def test_repeated_calls_give_same_prediction():
    f = make_filter()

    first = f.get_prediction(U).copy()
    second = f.get_prediction(U)

    # no state change between calls, so second prediction == first prediction
    np.testing.assert_allclose(second, first)


def test_omitted_u_matches_zero_u():
    f = make_filter()

    omitted = f.get_prediction()
    explicit = f.get_prediction(u=0)

    # u is optional with default 0, so both calls have identical inputs
    np.testing.assert_allclose(omitted, explicit)


@pytest.mark.parametrize("u", [0, U])
def test_matches_state_produced_by_predict(u):
    expected_filter = make_filter()
    expected_filter.predict(u)

    result = make_filter().get_prediction(u)

    # both describe the next state from the same x and u,
    # so get_prediction(u) == x after predict(u)
    np.testing.assert_allclose(result, expected_filter.x)


# LOOKS WRONG: the class warning says the code is believed incorrect and that predict does not update the covariance, where I would expect a validated filter whose covariance is propagated in predict or explicitly documented as handled in update, and passing these prediction tests does not remove that warning.
# NOT SETTLED: the prediction formula is not given, so no predicted value is checked against one; is it x = F x + B u, or something else, and which attributes hold the transition and control matrices?
# NOT SETTLED: the shape of a nonzero u is not stated; should it be a column of length dim_x, or of a separate control dimension mapped through a control matrix?
