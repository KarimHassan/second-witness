import numpy as np
import pandas as pd
import pytest

from sktime.performance_metrics.forecasting._functions import mean_squared_log_error

# Strictly positive data, so that any usual logarithm is defined.
Y_TRUE = np.array([1.0, 3.0, 10.0, 25.0])
Y_PRED = np.array([2.0, 3.0, 7.0, 40.0])
Y_TRUE_2D = np.array([[1.0, 5.0], [3.0, 8.0], [10.0, 2.0], [25.0, 4.0]])
Y_PRED_2D = np.array([[2.0, 9.0], [3.0, 6.0], [7.0, 2.5], [40.0, 11.0]])


def _pointwise(y_true, y_pred):
    """Loss of each time point on its own, as computed by the function."""
    return np.array(
        [
            mean_squared_log_error(y_true[i : i + 1], y_pred[i : i + 1])
            for i in range(len(y_true))
        ]
    )


@pytest.mark.parametrize("square_root", [False, True])
def test_perfect_forecast_is_zero(square_root):
    result = mean_squared_log_error(Y_TRUE, Y_TRUE.copy(), square_root=square_root)
    # every error is 0, so the mean is 0 and sqrt(0) = 0
    assert result == pytest.approx(0.0, abs=1e-12)


def test_imperfect_forecast_is_positive_float():
    result = mean_squared_log_error(Y_TRUE, Y_PRED)
    assert np.ndim(result) == 0
    # a mean of squares with at least one nonzero error is > 0
    assert result > 0


def test_result_is_mean_of_pointwise_losses():
    expected = _pointwise(Y_TRUE, Y_PRED).sum() / 4  # sum of 4 losses / 4
    assert mean_squared_log_error(Y_TRUE, Y_PRED) == pytest.approx(expected)


def test_exact_points_contribute_zero():
    single = mean_squared_log_error(np.array([4.0]), np.array([9.0]))
    result = mean_squared_log_error(
        np.array([4.0, 6.0, 6.0, 6.0]), np.array([9.0, 6.0, 6.0, 6.0])
    )
    assert result == pytest.approx(single / 4)  # (single + 0 + 0 + 0) / 4


def test_squared_error_is_symmetric():
    forward = mean_squared_log_error(Y_TRUE, Y_PRED)
    backward = mean_squared_log_error(Y_PRED, Y_TRUE)
    # (log a - log b)^2 = (log b - log a)^2
    assert forward == pytest.approx(backward)


def test_square_root_gives_rmsle():
    msle = mean_squared_log_error(Y_TRUE, Y_PRED)
    rmsle = mean_squared_log_error(Y_TRUE, Y_PRED, square_root=True)
    assert rmsle == pytest.approx(np.sqrt(msle))  # RMSLE = sqrt(MSLE)


def test_series_input_matches_numpy():
    result = mean_squared_log_error(pd.Series(Y_TRUE), pd.Series(Y_PRED))
    # same values, so same loss
    assert result == pytest.approx(mean_squared_log_error(Y_TRUE, Y_PRED))


def test_raw_values_gives_one_loss_per_output():
    result = mean_squared_log_error(Y_TRUE_2D, Y_PRED_2D, multioutput="raw_values")
    expected = [
        mean_squared_log_error(Y_TRUE_2D[:, j], Y_PRED_2D[:, j]) for j in range(2)
    ]  # each column on its own
    assert np.shape(result) == (2,)
    np.testing.assert_allclose(result, expected)


def test_raw_values_with_square_root():
    result = mean_squared_log_error(
        Y_TRUE_2D, Y_PRED_2D, multioutput="raw_values", square_root=True
    )
    expected = [
        np.sqrt(mean_squared_log_error(Y_TRUE_2D[:, j], Y_PRED_2D[:, j]))
        for j in range(2)
    ]  # sqrt of each column's MSLE
    np.testing.assert_allclose(result, expected)


def test_uniform_average_is_mean_of_raw_values():
    raw = mean_squared_log_error(Y_TRUE_2D, Y_PRED_2D, multioutput="raw_values")
    result = mean_squared_log_error(Y_TRUE_2D, Y_PRED_2D)
    assert result == pytest.approx((raw[0] + raw[1]) / 2)  # equal weights


def test_dataframe_input_matches_numpy():
    result = mean_squared_log_error(
        pd.DataFrame(Y_TRUE_2D), pd.DataFrame(Y_PRED_2D), multioutput="raw_values"
    )
    expected = mean_squared_log_error(
        Y_TRUE_2D, Y_PRED_2D, multioutput="raw_values"
    )  # same values, so same losses
    np.testing.assert_allclose(result, expected)


def test_equal_horizon_weights_match_unweighted():
    result = mean_squared_log_error(Y_TRUE, Y_PRED, horizon_weight=np.ones(4))
    # sum(1 * loss) / 4 = unweighted mean
    assert result == pytest.approx(mean_squared_log_error(Y_TRUE, Y_PRED))


def test_horizon_weights_give_weighted_mean():
    weights = np.array([1.0, 2.0, 3.0, 4.0])
    losses = _pointwise(Y_TRUE, Y_PRED)
    # (1*l0 + 2*l1 + 3*l2 + 4*l3) / (1 + 2 + 3 + 4)
    expected = np.dot(weights, losses) / 10
    result = mean_squared_log_error(Y_TRUE, Y_PRED, horizon_weight=weights)
    assert result == pytest.approx(expected)


def test_horizon_weights_apply_to_every_output():
    weights = np.array([1.0, 2.0, 3.0, 4.0])
    result = mean_squared_log_error(
        Y_TRUE_2D, Y_PRED_2D, horizon_weight=weights, multioutput="raw_values"
    )
    expected = [
        np.dot(weights, _pointwise(Y_TRUE_2D[:, j], Y_PRED_2D[:, j])) / 10
        for j in range(2)
    ]  # weighted sum of each column / (1 + 2 + 3 + 4)
    np.testing.assert_allclose(result, expected)


# NOT SETTLED: The logarithmic error has no formula (for example log(1 + y) or log(y), and which base), so no absolute value is tested; which is intended?
# NOT SETTLED: With square_root=True and multioutput='uniform_average', is the result the mean of each output's RMSLE or the square root of the averaged MSLE?
