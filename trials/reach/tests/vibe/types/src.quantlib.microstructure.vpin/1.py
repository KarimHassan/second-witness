import numpy as np
import pytest

from src.quantlib.microstructure import vpin


def test_one_bar_per_bucket_window_of_one():
    result = vpin([80, 50, 0], [20, 50, 100], bucket_size=100, n_buckets=1)
    # |80-20|/100 = 0.6; |50-50|/100 = 0; |0-100|/100 = 1
    np.testing.assert_allclose(result, [0.6, 0.0, 1.0])


def test_several_bars_aggregate_into_one_bucket():
    result = vpin([30, 10, 20], [10, 10, 20], bucket_size=100, n_buckets=1)
    # V_B = 30+10+20 = 60; V_S = 10+10+20 = 40; |60-40|/100 = 0.2
    np.testing.assert_allclose(result, [0.2])


def test_imbalance_is_netted_within_a_bucket():
    result = vpin([50, 0], [0, 50], bucket_size=100, n_buckets=1)
    # |50-50|/100 = 0 (absolute value is taken per bucket, not per bar)
    np.testing.assert_allclose(result, [0.0], atol=1e-12)


def test_large_one_sided_bar_fills_several_buckets():
    result = vpin([300], [0], bucket_size=100, n_buckets=1)
    # 300/100 = 3 buckets, each |100-0|/100 = 1
    np.testing.assert_allclose(result, [1.0, 1.0, 1.0])


def test_incomplete_final_bucket_is_excluded():
    result = vpin([100, 30], [0, 0], bucket_size=100, n_buckets=1)
    # 130 total volume gives 1 completed bucket: |100-0|/100 = 1
    np.testing.assert_allclose(result, [1.0])


def test_rolling_window_of_two():
    result = vpin([80, 50, 0, 70], [20, 50, 100, 30], bucket_size=100, n_buckets=2)
    # bucket imbalances: 60, 0, 100, 40; denominator 2*100 = 200
    # (60+0)/200 = 0.3; (0+100)/200 = 0.5; (100+40)/200 = 0.7
    np.testing.assert_allclose(result[-3:], [0.3, 0.5, 0.7])


def test_default_window_is_fifty_buckets():
    buy = [100] * 10 + [50] * 50
    sell = [0] * 10 + [50] * 50
    result = vpin(buy, sell, bucket_size=100)
    # windows ending at buckets 50..60 hold 10, 9, ..., 0 imbalanced buckets
    # value = k*100 / (50*100) for k = 10..0
    expected = np.arange(10, -1, -1) * 100 / 5000
    np.testing.assert_allclose(result[-11:], expected, atol=1e-12)


def test_swapping_buy_and_sell_gives_same_result():
    buy = [80, 50, 0, 70]
    sell = [20, 50, 100, 30]
    # |V_B - V_S| = |V_S - V_B|
    np.testing.assert_allclose(
        vpin(buy, sell, 100, n_buckets=1), vpin(sell, buy, 100, n_buckets=1)
    )


def test_scaling_volumes_and_bucket_size_is_invariant():
    buy = np.array([80, 50, 0, 70])
    sell = np.array([20, 50, 100, 30])
    # (10*|V_B - V_S|) / (10*V) is unchanged
    np.testing.assert_allclose(
        vpin(buy * 10, sell * 10, 1000, n_buckets=1),
        vpin(buy, sell, 100, n_buckets=1),
    )


def test_returns_one_dimensional_array_within_unit_interval():
    rng = np.random.default_rng(0)
    buy = rng.integers(0, 100, size=200)
    sell = rng.integers(0, 100, size=200)
    result = vpin(buy, sell, bucket_size=250, n_buckets=1)
    assert isinstance(result, np.ndarray)
    assert result.ndim == 1
    # completed buckets = floor(total volume / 250)
    assert len(result) == int((buy.sum() + sell.sum()) // 250)
    assert np.all((result >= 0) & (result <= 1 + 1e-12))


@pytest.mark.parametrize(
    "buy, sell",
    [
        ([1, 2], [1]),
        ([], []),
        ([-1, 2], [1, 1]),
        ([1, 1], [1, -2]),
        ([np.nan, 1], [1, 1]),
        ([1, 1], [1, np.nan]),
        ([np.inf, 1], [1, 1]),
        ([1, 1], [np.inf, 1]),
    ],
)
def test_invalid_volumes_raise(buy, sell):
    with pytest.raises(ValueError):
        vpin(buy, sell, bucket_size=1, n_buckets=1)


@pytest.mark.parametrize("bucket_size", [0, -10])
def test_non_positive_bucket_size_raises(bucket_size):
    with pytest.raises(ValueError):
        vpin([10], [10], bucket_size=bucket_size, n_buckets=1)


@pytest.mark.parametrize("n_buckets", [0, -1])
def test_non_positive_n_buckets_raises(n_buckets):
    with pytest.raises(ValueError):
        vpin([10], [10], bucket_size=10, n_buckets=n_buckets)


# LOOKS WRONG: VPIN is expanded as "Volume-Synchronized Probability of Toxicity", I would expect "Volume-Synchronized Probability of Informed Trading", because that is the name Easley et al. 2012 use.

# NOT SETTLED: When a bar with both buy and sell volume straddles a bucket boundary, should it be split pro rata by its buy/sell mix or allocated in some other order?
# NOT SETTLED: For the first n_buckets-1 completed buckets, should the output omit them, hold NaN, or use a partial window?
