import numpy as np
import pandas as pd
import pytest

from darts.utils.timeseries_generation import gaussian_timeseries


def _flat(ts):
    return ts.values().reshape(-1)


def test_returns_univariate_with_default_column_name():
    ts = gaussian_timeseries(length=7)
    # univariate: 7 time steps, 1 component
    assert ts.values().shape[:2] == (7, 1)
    assert list(ts.components) == ["gaussian"]


def test_custom_column_name():
    ts = gaussian_timeseries(length=3, column_name="noise")
    assert list(ts.components) == ["noise"]


def test_default_start_and_daily_freq():
    ts = gaussian_timeseries(length=5)
    # 2000-01-01 plus 0..4 days, so the last entry is 2000-01-05
    expected = pd.date_range("2000-01-01", "2000-01-05", freq="D")
    assert list(ts.time_index) == list(expected)


def test_timestamp_start_and_end():
    ts = gaussian_timeseries(
        start=pd.Timestamp("2001-03-01"), end=pd.Timestamp("2001-03-10")
    )
    # March 1 through March 10: 10 - 1 + 1 = 10 entries
    assert len(ts.time_index) == 10
    assert ts.time_index[0] == pd.Timestamp("2001-03-01")
    assert ts.time_index[-1] == pd.Timestamp("2001-03-10")


def test_timestamp_end_and_length():
    ts = gaussian_timeseries(start=None, end=pd.Timestamp("2000-01-10"), length=4)
    # 4 daily entries ending Jan 10: first is 10 - 3 = Jan 7
    expected = pd.date_range("2000-01-07", "2000-01-10", freq="D")
    assert list(ts.time_index) == list(expected)


def test_custom_datetime_freq():
    ts = gaussian_timeseries(start=pd.Timestamp("2000-01-01"), length=4, freq="h")
    # hours 0, 1, 2, 3
    expected = [pd.Timestamp("2000-01-01") + pd.Timedelta(hours=h) for h in range(4)]
    assert list(ts.time_index) == expected


def test_integer_start_and_length_default_step():
    ts = gaussian_timeseries(start=5, length=4)
    assert isinstance(ts.time_index, pd.RangeIndex)
    # step 1: 5, 6, 7, 8
    assert list(ts.time_index) == [5, 6, 7, 8]


def test_integer_start_length_and_step():
    ts = gaussian_timeseries(start=10, length=4, freq=2)
    # 10 + 2*k for k = 0..3
    assert list(ts.time_index) == [10, 12, 14, 16]


def test_integer_start_end_and_step():
    ts = gaussian_timeseries(start=10, end=16, freq=2)
    # (16 - 10) / 2 + 1 = 4 entries
    assert list(ts.time_index) == [10, 12, 14, 16]


def test_integer_end_and_length():
    ts = gaussian_timeseries(start=None, end=9, length=4)
    # first = 9 - (4 - 1) = 6
    assert list(ts.time_index) == [6, 7, 8, 9]


def test_start_end_and_length_together_rejected():
    with pytest.raises(Exception):
        gaussian_timeseries(start=0, end=9, length=10)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_dtype(dtype):
    ts = gaussian_timeseries(length=10, dtype=dtype)
    assert ts.values().dtype == dtype


def test_default_dtype_is_float64():
    assert gaussian_timeseries(length=10).values().dtype == np.float64


def test_default_distribution_is_standard_normal():
    np.random.seed(0)
    x = _flat(gaussian_timeseries(start=0, length=100_000))
    # mean 0; standard error = 1/sqrt(1e5) = 0.0032
    assert abs(x.mean() - 0.0) < 0.02
    # std 1; standard error = 1/sqrt(2e5) = 0.0022
    assert abs(x.std() - 1.0) < 0.02
    # P(|Z| < 1) = 0.6827
    assert abs(np.mean(np.abs(x) < 1) - 0.6827) < 0.01
    # P(|Z| < 2) = 0.9545
    assert abs(np.mean(np.abs(x) < 2) - 0.9545) < 0.005


def test_scalar_mean_and_std():
    np.random.seed(1)
    x = _flat(gaussian_timeseries(mean=10.0, std=3.0, start=0, length=100_000))
    # mean 10; standard error = 3/sqrt(1e5) = 0.0095
    assert abs(x.mean() - 10.0) < 0.06
    # std 3 (not variance 3, which would give 1.73); standard error = 0.0067
    assert abs(x.std() - 3.0) < 0.05


def test_samples_are_independent():
    np.random.seed(2)
    x = _flat(gaussian_timeseries(start=0, length=100_000))
    # independent draws: lag-1 correlation 0, standard error 0.0032
    assert abs(np.corrcoef(x[:-1], x[1:])[0, 1]) < 0.02


def test_array_mean_applies_per_step():
    np.random.seed(3)
    mean = np.array([-100.0, 0.0, 50.0, 1000.0])
    x = _flat(gaussian_timeseries(mean=mean, std=1e-6, length=4))
    # each value is its own step's mean, up to noise of order 1e-6
    np.testing.assert_allclose(x, [-100.0, 0.0, 50.0, 1000.0], atol=1e-4)


def test_covariance_matrix_diagonal_entries_are_variances():
    np.random.seed(4)
    n = 1000
    x = _flat(gaussian_timeseries(mean=5.0, std=4.0 * np.eye(n), length=n))
    # mean 5; standard error = 2/sqrt(1000) = 0.063
    assert abs(x.mean() - 5.0) < 0.4
    # covariance diagonal 4, so std = sqrt(4) = 2; standard error = 0.045
    assert abs(x.std() - 2.0) < 0.3


def test_covariance_matrix_correlates_steps():
    np.random.seed(5)
    n = 20
    cov = (1 - 1e-6) * np.ones((n, n)) + 1e-6 * np.eye(n)
    x = _flat(gaussian_timeseries(std=cov, length=n))
    # Var(x_i - x_j) = 1 + 1 - 2*(1 - 1e-6) = 2e-6, std = 0.0014
    assert np.ptp(x) < 0.02


def test_array_mean_with_covariance_matrix():
    np.random.seed(6)
    mean = np.array([1.0, 20.0, 300.0])
    x = _flat(gaussian_timeseries(mean=mean, std=1e-10 * np.eye(3), length=3))
    # noise std = sqrt(1e-10) = 1e-5
    np.testing.assert_allclose(x, [1.0, 20.0, 300.0], atol=1e-3)


# LOOKS WRONG: an array `std` of shape (length, length) is used as a covariance matrix, but a parameter named standard deviation would suggest standard deviations; its diagonal holds variances, unlike the scalar `std`.
# LOOKS WRONG: the result is called "white noise", but an array `mean` or a non-diagonal covariance gives a series with changing mean or correlated steps, which is not white noise.
# LOOKS WRONG: `end` is said to work with either `start` or `length`, but `start` defaults to '2000-01-01', so passing only `end` and `length` supplies all three unless `start=None` is also passed.
# NOT SETTLED: the type allows any array for `std`, but only (length, length) is described; is a 1-D array of length `length` accepted as per-step standard deviations?
