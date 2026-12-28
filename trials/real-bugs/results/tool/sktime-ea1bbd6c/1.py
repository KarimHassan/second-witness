import numpy as np
import pandas as pd
import pytest

from sktime.performance_metrics.forecasting._functions import mean_squared_log_error

# The documentation gives no formula (log(y) or log(1 + y), and which base), so
# no test pins a nonzero number to one. Expected values are either exactly 0 or
# follow from relations that hold under any of those choices. All inputs are > 0.

Y_TRUE = np.array([2.0, 5.0, 9.0, 14.0])
Y_PRED = np.array([3.0, 4.0, 12.0, 10.0])

Y_TRUE_2D = np.array([[2.0, 20.0], [5.0, 35.0], [9.0, 50.0], [14.0, 80.0]])
Y_PRED_2D = np.array([[3.0, 26.0], [4.0, 30.0], [12.0, 41.0], [10.0, 99.0]])


@pytest.mark.parametrize("square_root", [False, True])
def test_perfect_forecast_is_zero(square_root):
    # every log error is log(a) - log(a) = 0, so mean = 0 and sqrt(0) = 0
    result = mean_squared_log_error(Y_TRUE, Y_TRUE.copy(), square_root=square_root)
    assert result == pytest.approx(0.0)


def test_imperfect_forecast_is_positive_scalar():
    # a mean of squares with at least one nonzero term is > 0
    result = mean_squared_log_error(Y_TRUE, Y_PRED)
    assert np.ndim(result) == 0
    assert result > 0


def test_symmetric_in_true_and_pred():
    # (log a - log b)^2 = (log b - log a)^2
    forward = mean_squared_log_error(Y_TRUE, Y_PRED)
    backward = mean_squared_log_error(Y_PRED, Y_TRUE)
    assert forward == pytest.approx(backward)


def test_is_mean_of_single_step_errors():
    # expected = (e_0 + e_1 + e_2 + e_3) / 4, e_i being the error of step i alone
    singles = [
        mean_squared_log_error(Y_TRUE[i : i + 1], Y_PRED[i : i + 1]) for i in range(4)
    ]
    expected = sum(singles) / 4
    assert mean_squared_log_error(Y_TRUE, Y_PRED) == pytest.approx(expected)


def test_larger_overprediction_gives_larger_error():
    # |log 20 - log 10| > |log 12 - log 10|, with or without adding 1
    near = mean_squared_log_error(np.array([10.0]), np.array([12.0]))
    far = mean_squared_log_error(np.array([10.0]), np.array([20.0]))
    assert far > near


def test_square_root_is_root_of_msle():
    # RMSLE = sqrt(MSLE)
    msle = mean_squared_log_error(Y_TRUE, Y_PRED)
    rmsle = mean_squared_log_error(Y_TRUE, Y_PRED, square_root=True)
    assert rmsle == pytest.approx(np.sqrt(msle))


def test_pandas_series_matches_numpy():
    # the container type does not change the values, so the loss is the same
    expected = mean_squared_log_error(Y_TRUE, Y_PRED)
    result = mean_squared_log_error(pd.Series(Y_TRUE), pd.Series(Y_PRED))
    assert result == pytest.approx(expected)


@pytest.mark.parametrize("square_root", [False, True])
def test_raw_values_match_each_column(square_root):
    # one loss per output, each equal to the univariate loss of that column
    expected = [
        mean_squared_log_error(
            Y_TRUE_2D[:, j], Y_PRED_2D[:, j], square_root=square_root
        )
        for j in range(2)
    ]
    result = mean_squared_log_error(
        Y_TRUE_2D, Y_PRED_2D, multioutput="raw_values", square_root=square_root
    )
    assert np.shape(result) == (2,)
    np.testing.assert_allclose(result, expected)


def test_uniform_average_is_mean_of_raw_values():
    # expected = (raw_0 + raw_1) / 2
    raw = mean_squared_log_error(Y_TRUE_2D, Y_PRED_2D, multioutput="raw_values")
    expected = (raw[0] + raw[1]) / 2
    result = mean_squared_log_error(Y_TRUE_2D, Y_PRED_2D)
    assert result == pytest.approx(expected)


def test_dataframe_raw_values_match_numpy():
    # same numbers in a DataFrame give the same per-column losses
    expected = mean_squared_log_error(Y_TRUE_2D, Y_PRED_2D, multioutput="raw_values")
    result = mean_squared_log_error(
        pd.DataFrame(Y_TRUE_2D), pd.DataFrame(Y_PRED_2D), multioutput="raw_values"
    )
    np.testing.assert_allclose(result, expected)


@pytest.mark.parametrize("square_root", [False, True])
def test_equal_horizon_weights_match_unweighted(square_root):
    # equal weights: sum(1 * e_i) / sum(1) = mean(e_i)
    expected = mean_squared_log_error(Y_TRUE, Y_PRED, square_root=square_root)
    result = mean_squared_log_error(
        Y_TRUE, Y_PRED, horizon_weight=np.ones(4), square_root=square_root
    )
    assert result == pytest.approx(expected)


def test_horizon_weights_form_weighted_mean():
    # expected = (1*e_0 + 2*e_1 + 3*e_2 + 4*e_3) / (1 + 2 + 3 + 4)
    e = [mean_squared_log_error(Y_TRUE[i : i + 1], Y_PRED[i : i + 1]) for i in range(4)]
    expected = (1 * e[0] + 2 * e[1] + 3 * e[2] + 4 * e[3]) / 10
    result = mean_squared_log_error(
        Y_TRUE, Y_PRED, horizon_weight=np.array([1.0, 2.0, 3.0, 4.0])
    )
    assert result == pytest.approx(expected)


# NOT SETTLED: the logarithm's argument and base are not given; is MSLE computed with ln(1 + y), as in scikit-learn, or with another form such as ln(y)?
# NOT SETTLED: with several outputs, square_root=True and 'uniform_average' could mean the average of per-output RMSLEs or the root of the average MSLE; which is intended?
