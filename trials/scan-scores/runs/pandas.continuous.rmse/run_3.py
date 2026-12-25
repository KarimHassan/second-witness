import numpy as np
import pandas as pd
import pytest

from scores.pandas.continuous import rmse


def test_documented_example():
    fcst = pd.Series([1.5, 0.7, 1.4], name="forecast")
    obs = pd.Series([1.2, 0.8, 1.5], name="observed")
    # errors 0.3, -0.1, -0.1; squares 0.09 + 0.01 + 0.01 = 0.11; sqrt(0.11 / 3)
    expected = np.sqrt(0.11 / 3)
    assert float(rmse(fcst, obs)) == pytest.approx(expected)


def test_perfect_forecast_is_zero():
    data = pd.Series([-2.0, 0.0, 3.5, 10.0])
    # every error is 0, so sqrt(0 / 4) = 0
    assert float(rmse(data, data.copy())) == pytest.approx(0.0)


def test_single_pair_is_absolute_error():
    # sqrt((2 - 7)^2 / 1) = sqrt(25) = 5
    assert float(rmse(pd.Series([2.0]), pd.Series([7.0]))) == pytest.approx(5.0)


def test_errors_of_mixed_sign_do_not_cancel():
    fcst = pd.Series([3.0, -3.0])
    obs = pd.Series([0.0, 0.0])
    # sqrt((9 + 9) / 2) = 3
    assert float(rmse(fcst, obs)) == pytest.approx(3.0)


def test_root_of_mean_square_not_mean_absolute_error():
    fcst = pd.Series([0.0, 0.0, 0.0, 8.0])
    obs = pd.Series([0.0, 0.0, 0.0, 0.0])
    # sqrt(64 / 4) = 4 (the mean absolute error would be 2)
    assert float(rmse(fcst, obs)) == pytest.approx(4.0)


def test_integer_input_gives_fractional_result():
    fcst = pd.Series([1, 2])
    obs = pd.Series([0, 0])
    # sqrt((1 + 4) / 2) = sqrt(2.5)
    assert float(rmse(fcst, obs)) == pytest.approx(np.sqrt(2.5))


def test_symmetric_in_arguments():
    fcst = pd.Series([1.0, 5.0, -4.0])
    obs = pd.Series([2.0, 1.0, 4.0])
    # squares 1 + 16 + 64 = 81; sqrt(81 / 3) = sqrt(27)
    assert float(rmse(fcst, obs)) == pytest.approx(np.sqrt(27.0))
    assert float(rmse(obs, fcst)) == pytest.approx(np.sqrt(27.0))


def test_non_default_index_matching_labels():
    fcst = pd.Series([4.0, 6.0], index=["a", "b"])
    obs = pd.Series([1.0, 2.0], index=["a", "b"])
    # sqrt((9 + 16) / 2) = sqrt(12.5)
    assert float(rmse(fcst, obs)) == pytest.approx(np.sqrt(12.5))


def test_default_is_not_angular():
    fcst = pd.Series([350.0])
    obs = pd.Series([10.0])
    # linear error 350 - 10 = 340
    assert float(rmse(fcst, obs)) == pytest.approx(340.0)
    assert float(rmse(fcst, obs, is_angular=False)) == pytest.approx(340.0)


def test_angular_wraps_across_north():
    fcst = pd.Series([350.0, 10.0, 180.0])
    obs = pd.Series([10.0, 350.0, 90.0])
    # circular errors 20, 20, 90; sqrt((400 + 400 + 8100) / 3) = sqrt(8900 / 3)
    expected = np.sqrt(8900 / 3)
    assert float(rmse(fcst, obs, is_angular=True)) == pytest.approx(expected)


def test_angular_difference_greater_than_180():
    fcst = pd.Series([0.0, 300.0])
    obs = pd.Series([270.0, 30.0])
    # circular errors: 360 - 270 = 90 and 360 - 270 = 90; sqrt((8100 + 8100) / 2) = 90
    assert float(rmse(fcst, obs, is_angular=True)) == pytest.approx(90.0)


def test_angular_small_differences_match_linear():
    fcst = pd.Series([20.0, 100.0])
    obs = pd.Series([23.0, 96.0])
    # errors 3 and 4; sqrt((9 + 16) / 2) = sqrt(12.5)
    assert float(rmse(fcst, obs, is_angular=True)) == pytest.approx(np.sqrt(12.5))


def test_angular_opposite_directions():
    fcst = pd.Series([0.0, 270.0])
    obs = pd.Series([180.0, 90.0])
    # both circular errors are 180; sqrt((32400 + 32400) / 2) = 180
    assert float(rmse(fcst, obs, is_angular=True)) == pytest.approx(180.0)


# LOOKS WRONG: the signature says it returns PandasType and the Returns section says pandas.Series, but the example returns np.float64; I would expect the return type to be documented as a float, since all dimensions are reduced.
# NOT SETTLED: missing values: should a pair containing NaN be dropped from the mean (and from n), or should the result be NaN?
# NOT SETTLED: differing index labels: should fcst and obs be matched by label using only the shared labels, or should unmatched labels make the result NaN or be rejected?
