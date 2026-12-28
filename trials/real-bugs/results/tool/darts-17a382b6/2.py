import numpy as np
import pandas as pd
import pytest

from darts.utils.timeseries_generation import gaussian_timeseries


@pytest.fixture(autouse=True)
def _seed():
    np.random.seed(12345)


def test_default_start_freq_name_and_dtype():
    ts = gaussian_timeseries(length=5)
    # 5 daily steps from the default start: Jan 1, 2, 3, 4, 5
    expected = pd.date_range("2000-01-01", "2000-01-05", freq="D")
    assert ts.time_index.equals(expected)
    assert list(ts.components) == ["gaussian"]
    values = ts.values()
    assert values.shape == (5, 1)  # 5 steps, univariate
    assert values.dtype == np.float64
    assert np.isfinite(values).all()


def test_start_and_end_timestamps():
    ts = gaussian_timeseries(
        start=pd.Timestamp("2001-03-01"), end=pd.Timestamp("2001-03-10")
    )
    # March 1 through March 10 inclusive = 10 days
    assert ts.time_index.equals(pd.date_range("2001-03-01", periods=10, freq="D"))
    assert ts.values().shape == (10, 1)


def test_end_and_length_timestamps():
    ts = gaussian_timeseries(start=None, end=pd.Timestamp("2000-01-10"), length=4)
    # 4 daily steps ending on Jan 10: 10 - 4 + 1 = Jan 7
    assert ts.time_index.equals(pd.date_range("2000-01-07", "2000-01-10", freq="D"))


def test_custom_datetime_frequency():
    ts = gaussian_timeseries(start=pd.Timestamp("2000-01-01"), length=4, freq="2D")
    # Jan 1, 1+2=3, 3+2=5, 5+2=7
    expected = pd.DatetimeIndex(
        ["2000-01-01", "2000-01-03", "2000-01-05", "2000-01-07"]
    )
    assert ts.time_index.equals(expected)


def test_integer_start_default_step():
    ts = gaussian_timeseries(start=3, length=5)
    assert isinstance(ts.time_index, pd.RangeIndex)
    # step 1: 3, 4, 5, 6, 7
    assert list(ts.time_index) == [3, 4, 5, 6, 7]


def test_integer_start_end_step():
    ts = gaussian_timeseries(start=10, end=20, freq=2)
    assert isinstance(ts.time_index, pd.RangeIndex)
    # (20 - 10) / 2 + 1 = 6 entries
    assert list(ts.time_index) == [10, 12, 14, 16, 18, 20]


def test_integer_end_and_length():
    ts = gaussian_timeseries(start=None, end=9, length=5)
    assert isinstance(ts.time_index, pd.RangeIndex)
    # 9 - 5 + 1 = 5, so 5..9
    assert list(ts.time_index) == [5, 6, 7, 8, 9]


def test_custom_column_name():
    ts = gaussian_timeseries(length=3, column_name="noise")
    assert list(ts.components) == ["noise"]


def test_float32_dtype():
    ts = gaussian_timeseries(length=10, dtype=np.float32)
    assert ts.values().dtype == np.float32


def test_default_distribution_is_standard_normal():
    n = 100_000
    x = gaussian_timeseries(start=0, length=n).values().ravel()
    # mean 0; standard error = 1 / sqrt(1e5) = 0.0032
    assert x.mean() == pytest.approx(0.0, abs=0.02)
    # std 1; standard error = 1 / sqrt(2e5) = 0.0022
    assert x.std() == pytest.approx(1.0, abs=0.02)
    # P(|Z| < 1) = 0.6827 for a gaussian
    assert np.mean(np.abs(x) < 1) == pytest.approx(0.6827, abs=0.01)
    # P(|Z| < 2) = 0.9545
    assert np.mean(np.abs(x) < 2) == pytest.approx(0.9545, abs=0.005)


def test_scalar_std_is_standard_deviation():
    n = 100_000
    x = gaussian_timeseries(mean=5.0, std=3.0, start=0, length=n).values().ravel()
    # mean 5; standard error = 3 / sqrt(1e5) = 0.0095
    assert x.mean() == pytest.approx(5.0, abs=0.06)
    # std 3 (not variance 3, which would give 1.732); SE = 3 / sqrt(2e5) = 0.0067
    assert x.std() == pytest.approx(3.0, abs=0.05)


def test_values_are_serially_uncorrelated():
    x = gaussian_timeseries(start=0, length=100_000).values().ravel()
    # independent samples: lag-1 correlation 0, SE = 1 / sqrt(1e5) = 0.0032
    assert np.corrcoef(x[:-1], x[1:])[0, 1] == pytest.approx(0.0, abs=0.02)


def test_array_mean_applies_per_time_step():
    mean = np.array([0.0, 10.0, -20.0, 30.0, -40.0])
    ts = gaussian_timeseries(mean=mean, std=1e-6, length=5)
    # each value = its own mean + noise of order 1e-6
    np.testing.assert_allclose(ts.values().ravel(), mean, atol=1e-4)


def test_diagonal_covariance_matrix_uses_variances():
    n = 1000
    cov = 4.0 * np.eye(n)
    x = gaussian_timeseries(mean=7.0, std=cov, length=n).values().ravel()
    assert x.shape == (n,)
    # mean 7; SE = 2 / sqrt(1000) = 0.063
    assert x.mean() == pytest.approx(7.0, abs=0.4)
    # covariance diagonal 4 -> std sqrt(4) = 2; SE = 2 / sqrt(2000) = 0.045
    assert x.std() == pytest.approx(2.0, abs=0.3)


def test_fully_correlated_covariance_matrix():
    cov = np.ones((10, 10))
    x = gaussian_timeseries(std=cov, length=10).values().ravel()
    # unit variances and all correlations 1 -> every value is the same draw
    np.testing.assert_allclose(x, np.full(10, x[0]), atol=1e-5)


# LOOKS WRONG: `std` is documented as a standard deviation but a (length, length) array is used as a covariance matrix, I would expect consistent units or a separate `cov` argument, since a covariance holds variances (diagonal 4 means std 2).
# LOOKS WRONG: the summary says all values are sampled independently, I would expect this to be limited to scalar or diagonal cases, since a covariance matrix with non-zero off-diagonal entries makes the values dependent.
