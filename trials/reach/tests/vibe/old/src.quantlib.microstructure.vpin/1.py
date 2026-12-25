import numpy as np
import pytest

from src.quantlib.microstructure import vpin


def test_single_bucket_window_gives_each_bucket_imbalance():
    result = vpin([7.0, 2.0, 5.0], [3.0, 8.0, 5.0], bucket_size=10.0, n_buckets=1)
    # |7-3|/10 = 0.4, |2-8|/10 = 0.6, |5-5|/10 = 0.0
    np.testing.assert_allclose(result, [0.4, 0.6, 0.0], atol=1e-12)


def test_rolling_window_averages_bucket_imbalances():
    result = vpin([7.0, 2.0, 5.0], [3.0, 8.0, 5.0], bucket_size=10.0, n_buckets=2)
    # (4+6)/(2*10) = 0.5, (6+0)/(2*10) = 0.3
    np.testing.assert_allclose(result[-2:], [0.5, 0.3], atol=1e-12)


def test_absolute_value_is_taken_per_bucket_before_summing():
    result = vpin([10.0, 0.0], [0.0, 10.0], bucket_size=10.0, n_buckets=2)
    # (|10-0| + |0-10|)/(2*10) = 1.0
    assert result[-1] == pytest.approx(1.0)


def test_small_bars_are_aggregated_into_one_bucket():
    result = vpin([3.0, 1.0], [1.0, 5.0], bucket_size=10.0, n_buckets=1)
    # V_B = 3+1 = 4, V_S = 1+5 = 6, |4-6|/10 = 0.2
    np.testing.assert_allclose(result, [0.2], atol=1e-12)


def test_large_bar_fills_several_buckets():
    result = vpin([30.0], [10.0], bucket_size=10.0, n_buckets=1)
    # 40/10 = 4 buckets, each 7.5 buy and 2.5 sell: |7.5-2.5|/10 = 0.5
    np.testing.assert_allclose(result, [0.5] * 4, atol=1e-12)


def test_straddling_bar_is_split_in_its_own_buy_sell_ratio():
    result = vpin([6.0, 2.0], [0.0, 6.0], bucket_size=8.0, n_buckets=1)
    # bucket 1: 6 buy + 2 units of bar 2 (0.5 buy, 1.5 sell): |6.5-1.5|/8 = 0.625
    # bucket 2: remaining 6 units (1.5 buy, 4.5 sell): |1.5-4.5|/8 = 0.375
    np.testing.assert_allclose(result, [0.625, 0.375], atol=1e-12)


def test_incomplete_final_bucket_is_excluded():
    result = vpin([8.0, 3.0], [2.0, 0.0], bucket_size=10.0, n_buckets=1)
    # one complete bucket: |8-2|/10 = 0.6; the remaining 3 units do not fill a bucket
    np.testing.assert_allclose(result, [0.6], atol=1e-12)


def test_default_window_is_fifty_buckets():
    buy = [4.0] * 25 + [2.0] * 26
    sell = [0.0] * 25 + [2.0] * 26
    result = vpin(buy, sell, bucket_size=4.0)
    # buckets 1-50: 25*4/(50*4) = 0.5
    # buckets 2-51: 24*4/(50*4) = 0.48
    np.testing.assert_allclose(result[-2:], [0.5, 0.48], atol=1e-12)


@pytest.mark.parametrize("buy, sell, expected", [
    (10.0, 0.0, 1.0),  # |10-0|/10 = 1
    (0.0, 10.0, 1.0),  # |0-10|/10 = 1
    (5.0, 5.0, 0.0),   # |5-5|/10 = 0
])
def test_extreme_and_balanced_flow(buy, sell, expected):
    result = vpin([buy] * 3, [sell] * 3, bucket_size=10.0, n_buckets=3)
    assert result[-1] == pytest.approx(expected)


def test_zero_volume_bar_does_not_change_result():
    result = vpin([7.0, 0.0, 2.0], [3.0, 0.0, 8.0], bucket_size=10.0, n_buckets=2)
    # (|7-3| + |2-8|)/(2*10) = 0.5
    assert result[-1] == pytest.approx(0.5)


def test_returns_one_dimensional_array_within_unit_interval():
    rng = np.random.default_rng(0)
    buy = rng.uniform(0.0, 20.0, size=200)
    sell = rng.uniform(0.0, 20.0, size=200)
    result = vpin(buy, sell, bucket_size=15.0, n_buckets=5)
    assert isinstance(result, np.ndarray)
    assert result.ndim == 1
    assert result.size > 0
    assert np.all(result >= -1e-12)
    assert np.all(result <= 1.0 + 1e-12)


def test_inputs_are_not_modified():
    buy = np.array([6.0, 2.0])
    sell = np.array([0.0, 6.0])
    vpin(buy, sell, bucket_size=8.0, n_buckets=1)
    np.testing.assert_array_equal(buy, [6.0, 2.0])
    np.testing.assert_array_equal(sell, [0.0, 6.0])


@pytest.mark.parametrize("buy, sell", [
    ([1.0, 2.0], [1.0]),
    ([], []),
    ([-1.0], [2.0]),
    ([2.0], [-1.0]),
    ([np.nan], [1.0]),
    ([1.0], [np.nan]),
    ([np.inf], [1.0]),
    ([1.0], [np.inf]),
])
def test_invalid_volumes_raise(buy, sell):
    with pytest.raises(ValueError):
        vpin(buy, sell, bucket_size=1.0, n_buckets=1)


@pytest.mark.parametrize("bucket_size", [0.0, -1.0])
def test_non_positive_bucket_size_raises(bucket_size):
    with pytest.raises(ValueError):
        vpin([1.0], [1.0], bucket_size=bucket_size, n_buckets=1)


@pytest.mark.parametrize("n_buckets", [0, -1])
def test_non_positive_n_buckets_raises(n_buckets):
    with pytest.raises(ValueError):
        vpin([1.0], [1.0], bucket_size=1.0, n_buckets=n_buckets)


# LOOKS WRONG: VPIN is expanded as "Volume-Synchronized Probability of Toxicity", I would expect "Volume-Synchronized Probability of Informed Trading", because that is what Easley et al. call it (it is used to measure flow toxicity).

# NOT SETTLED: the output before N buckets have completed: should those positions be omitted, filled with NaN, or computed over the shorter window (and with which denominator)?
