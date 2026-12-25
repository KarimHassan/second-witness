import numpy as np
import pytest

from src.quantlib.microstructure import vpin


def check(result, expected):
    assert isinstance(result, np.ndarray)
    assert result.ndim == 1
    assert result.shape == (len(expected),)
    np.testing.assert_allclose(result, expected, rtol=0, atol=1e-9)


def test_one_bar_per_bucket_single_bucket_window():
    result = vpin([10, 5, 2], [0, 5, 8], bucket_size=10, n_buckets=1)
    # |10-0|/10 = 1.0; |5-5|/10 = 0.0; |2-8|/10 = 0.6
    check(result, [1.0, 0.0, 0.6])


def test_several_bars_net_within_one_bucket():
    result = vpin([10, 0], [0, 10], bucket_size=20, n_buckets=1)
    # |10-10|/(1*20) = 0.0
    check(result, [0.0])


def test_large_bar_is_split_across_buckets_in_proportion():
    result = vpin([30], [10], bucket_size=20, n_buckets=1)
    # 40 units make 2 buckets, each 15 buy and 5 sell: |15-5|/20 = 0.5
    check(result, [0.5, 0.5])


def test_bar_straddling_bucket_boundary_one_sided_bars():
    result = vpin([6, 0], [0, 14], bucket_size=10, n_buckets=1)
    # bucket 1: 6 buy + 4 sell, |6-4|/10 = 0.2
    # bucket 2: 10 sell, |0-10|/10 = 1.0
    check(result, [0.2, 1.0])


def test_mixed_bar_straddling_boundary_is_split_in_proportion():
    result = vpin([8, 3], [0, 9], bucket_size=10, n_buckets=1)
    # bar 2 is 25% buy. Bucket 1 takes 2 units of it: 0.5 buy, 1.5 sell
    # bucket 1: |8.5-1.5|/10 = 0.7
    # bucket 2: remaining 10 units: |2.5-7.5|/10 = 0.5
    check(result, [0.7, 0.5])


def test_incomplete_final_bucket_is_excluded():
    result = vpin([10, 7], [0, 0], bucket_size=10, n_buckets=1)
    # 17 units give only 1 completed bucket: |10-0|/10 = 1.0
    check(result, [1.0])


def test_no_completed_bucket_gives_empty_result():
    result = vpin([3], [2], bucket_size=10, n_buckets=1)
    # 5 units < 10, so there are no completed buckets
    check(result, [])


@pytest.mark.parametrize(
    "n_buckets, expected",
    [
        # bucket imbalances are 10, 0, 6, 4
        # (10+0)/20 = 0.5; (0+6)/20 = 0.3; (6+4)/20 = 0.5
        (2, [0.5, 0.3, 0.5]),
        # (10+0+6)/30 = 16/30; (0+6+4)/30 = 10/30
        (3, [16 / 30, 10 / 30]),
        # (10+0+6+4)/40 = 0.5
        (4, [0.5]),
    ],
)
def test_full_rolling_windows(n_buckets, expected):
    result = vpin([10, 5, 2, 7], [0, 5, 8, 3], bucket_size=10, n_buckets=n_buckets)
    # Only the trailing full-window values are compared
    assert result.ndim == 1
    assert len(result) >= len(expected)
    np.testing.assert_allclose(result[-len(expected):], expected, rtol=0, atol=1e-9)


def test_absolute_value_is_taken_per_bucket_not_over_window():
    result = vpin([10, 0], [0, 10], bucket_size=10, n_buckets=2)
    # (|10-0| + |0-10|)/(2*10) = 1.0, not |10-10|/20 = 0
    assert result[-1] == pytest.approx(1.0)


def test_default_window_is_fifty_buckets():
    buy = [10] * 10 + [5] * 50
    sell = [0] * 10 + [5] * 50
    result = vpin(buy, sell, bucket_size=10)
    # window ending at bucket t (50..60) holds 60-t one-sided buckets
    # value = (60-t)*10/(50*10) = (60-t)/50
    expected = [(60 - t) / 50 for t in range(50, 61)]
    assert len(result) >= len(expected)
    np.testing.assert_allclose(result[-11:], expected, rtol=0, atol=1e-9)


def test_fractional_volumes():
    result = vpin([0.75], [0.25], bucket_size=0.5, n_buckets=1)
    # 2 buckets, each 0.375 buy and 0.125 sell: 0.25/0.5 = 0.5
    check(result, [0.5, 0.5])


def test_zero_volume_bars_do_not_change_result():
    result = vpin([0, 8, 0, 2, 0], [0, 2, 0, 8, 0], bucket_size=10, n_buckets=1)
    # |8-2|/10 = 0.6; |2-8|/10 = 0.6
    check(result, [0.6, 0.6])


def test_swapping_buy_and_sell_leaves_vpin_unchanged():
    buy = np.array([8.0, 3.0, 12.0, 1.0])
    sell = np.array([0.0, 9.0, 4.0, 3.0])
    np.testing.assert_allclose(
        vpin(buy, sell, 10, 2), vpin(sell, buy, 10, 2), rtol=0, atol=1e-9
    )


def test_scaling_volumes_and_bucket_size_leaves_vpin_unchanged():
    buy = np.array([8.0, 3.0, 12.0, 1.0])
    sell = np.array([0.0, 9.0, 4.0, 3.0])
    np.testing.assert_allclose(
        vpin(buy, sell, 10, 2), vpin(buy * 4, sell * 4, 40, 2), rtol=0, atol=1e-9
    )


def test_values_lie_in_unit_interval():
    rng = np.random.default_rng(0)
    buy = rng.integers(0, 100, 500)
    sell = rng.integers(0, 100, 500)
    result = vpin(buy, sell, bucket_size=137, n_buckets=10)
    assert result.size > 0
    assert np.all(np.isfinite(result))
    assert np.all((result >= -1e-12) & (result <= 1 + 1e-12))


@pytest.mark.parametrize(
    "buy, sell",
    [
        ([1, 2], [1]),
        ([], []),
        ([-1, 2], [1, 1]),
        ([1, 1], [2, -1]),
        ([np.nan], [1]),
        ([1], [np.nan]),
        ([np.inf], [1]),
        ([1], [np.inf]),
    ],
)
def test_invalid_volumes_raise(buy, sell):
    with pytest.raises(ValueError):
        vpin(buy, sell, bucket_size=1, n_buckets=1)


@pytest.mark.parametrize("bucket_size", [0, -1])
def test_non_positive_bucket_size_raises(bucket_size):
    with pytest.raises(ValueError):
        vpin([10], [10], bucket_size=bucket_size, n_buckets=1)


@pytest.mark.parametrize("n_buckets", [0, -1])
def test_non_positive_n_buckets_raises(n_buckets):
    with pytest.raises(ValueError):
        vpin([10], [10], bucket_size=1, n_buckets=n_buckets)


# LOOKS WRONG: VPIN is expanded as "Volume-Synchronized Probability of Toxicity", I would expect "Volume-Synchronized Probability of Informed Trading", which is the name used by Easley et al. (2012).

# NOT SETTLED: output before n_buckets buckets have completed: should those positions be omitted, filled with NaN, or computed over the partial window (and with which denominator)?
