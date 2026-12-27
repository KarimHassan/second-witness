import numpy as np
import pytest

from filterpy.hinfinity.hinfinity_filter import HInfinityFilter


def make_filter():
    f = HInfinityFilter(dim_x=2, dim_z=1, gamma=0.5)
    f.x = np.array([[2.0], [4.0]])
    f.F = np.array([[1.0, 0.5], [0.0, 1.0]])
    return f


def test_prediction_without_control_applies_state_transition():
    f = make_filter()
    # F x = [1*2 + 0.5*4, 0*2 + 1*4] = [4, 4]
    expected = np.array([[4.0], [4.0]])
    result = f.get_prediction()
    assert isinstance(result, np.ndarray)
    assert result.shape == (2, 1)
    np.testing.assert_allclose(result, expected)


def test_prediction_with_three_states():
    f = HInfinityFilter(dim_x=3, dim_z=1, gamma=0.5)
    f.x = np.array([[1.0], [2.0], [4.0]])
    f.F = np.array([[1.0, 1.0, 0.5],
                    [0.0, 1.0, 1.0],
                    [0.0, 0.0, 1.0]])
    # row 0: 1*1 + 1*2 + 0.5*4 = 5
    # row 1: 1*2 + 1*4 = 6
    # row 2: 1*4 = 4
    expected = np.array([[5.0], [6.0], [4.0]])
    np.testing.assert_allclose(f.get_prediction(), expected)


def test_prediction_with_negative_values():
    f = make_filter()
    f.x = np.array([[-3.0], [-2.0]])
    # [1*(-3) + 0.5*(-2), 1*(-2)] = [-4, -2]
    expected = np.array([[-4.0], [-2.0]])
    np.testing.assert_allclose(f.get_prediction(), expected)


def test_explicit_zero_control_matches_default():
    f = make_filter()
    # F x = [2 + 2, 4] = [4, 4], with no control contribution
    expected = np.array([[4.0], [4.0]])
    np.testing.assert_allclose(f.get_prediction(u=0), expected)
    np.testing.assert_allclose(f.get_prediction(), expected)


def test_prediction_does_not_alter_filter_state():
    f = make_filter()
    before = {name: np.copy(getattr(f, name))
              for name in ("x", "F", "P", "Q", "u")}
    f.get_prediction()
    for name, value in before.items():
        np.testing.assert_array_equal(getattr(f, name), value, err_msg=name)


def test_repeated_predictions_do_not_advance_state():
    f = make_filter()
    # each call starts from x = [2, 4], so each gives [4, 4], never [6, 4]
    expected = np.array([[4.0], [4.0]])
    for _ in range(3):
        np.testing.assert_allclose(f.get_prediction(), expected)


def test_prediction_matches_state_after_predict():
    f = make_filter()
    # F x = [2 + 0.5*4, 4] = [4, 4]
    expected = np.array([[4.0], [4.0]])
    predicted = f.get_prediction()
    f.predict()
    np.testing.assert_allclose(predicted, expected)
    np.testing.assert_allclose(f.x, expected)


# LOOKS WRONG: the class warns "I do not believe this code is correct. DO NOT USE THIS", I would expect a validated implementation before it is used in research, and passing these get_prediction tests does not show that the filter is correct.
# LOOKS WRONG: `dim_x` is said to set the default size of `u`, I would expect the control input to have its own dimension, because the number of controls need not equal the number of states.

# NOT SETTLED: how a nonzero `u` enters the prediction is not stated; is it added directly to the state or mapped through a control matrix, and if so which attribute and shape?
