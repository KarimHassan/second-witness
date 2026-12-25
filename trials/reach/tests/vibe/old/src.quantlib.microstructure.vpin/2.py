import numpy as np
import pytest

from src.quantlib.microstructure import vpin


def test_one_bar_per_bucket_single_bucket_window():
    out = vpin([10, 5, 8], [0, 5, 2], bucket_size=10, n_buckets=1)
    # |10-0|/10 = 1.0; |5-5|/10 = 0.0; |8-2|/10 = 0.6
    np.testing.assert_allclose(out, [1.0, 0.0, 0.6], atol=1e-12)


def test_returns_one_dimensional_ndarray():
    out = vpin(np.array([7.0, 2.0]), np.array([3.0, 8.0]), bucket_size=10.0, n_buckets=1)
    assert isinstance(out, np.ndarray)
    assert out.ndim == 1
    # |7-3|/10 = 0.4; |2-8|/10 = 0.6
    np.testing.assert_allclose(out, [0.4, 0.6], atol=1e-12)


def test_several_bars_are_netted_within_a_bucket():
    out = vpin([3, 1, 4], [1, 1, 0], bucket_size=10, n_buckets=1)
    # V_B = 3+1+4 = 8; V_S = 1+1+0 = 2; |8-2|/10 = 0.6
    np.testing.assert_allclose(out, [0.6], atol=1e-12)


def test_opposite_bars_cancel_within_a_bucket():
    out = vpin([5, 0], [0, 5], bucket_size=10, n_buckets=1)
    # |5-5|/10 = 0.0
    np.testing.assert_allclose(out, [0.0], atol=1e-12)


def test_rolling_window_uses_absolute_imbalances():
    out = vpin([10, 5, 0, 8], [0, 5, 10, 2], bucket_size=10, n_buckets=2)
    # bucket imbalances: 10, 0, 10, 6
    # (10+0)/20 = 0.5; (0+10)/20 = 0.5; (10+6)/20 = 0.8
    np.testing.assert_allclose(out[-3:], [0.5, 0.5, 0.8], atol=1e-12)


def test_bar_straddling_a_bucket_boundary_is_split():
    out = vpin([15, 0], [0, 5], bucket_size=10, n_buckets=1)
    # bucket 1: 10 buy -> 10/10 = 1.0
    # bucket 2: 5 buy + 5 sell -> |5-5|/10 = 0.0
    np.testing.assert_allclose(out, [1.0, 0.0], atol=1e-12)


def test_large_bar_fills_several_buckets():
    out = vpin([35], [0], bucket_size=10, n_buckets=1)
    # 35 // 10 = 3 completed buckets, each 10/10 = 1.0; remaining 5 incomplete
    np.testing.assert_allclose(out, [1.0, 1.0, 1.0], atol=1e-12)


def test_mixed_bar_split_keeps_its_buy_sell_proportion():
    out = vpin([12], [8], bucket_size=10, n_buckets=1)
    # total 20 -> 2 buckets, each 6 buy and 4 sell: |6-4|/10 = 0.2
    np.testing.assert_allclose(out, [0.2, 0.2], atol=1e-12)


def test_incomplete_final_bucket_is_excluded():
    out = vpin([10, 4], [0, 0], bucket_size=10, n_buckets=1)
    # bucket 1: 10/10 = 1.0; the last 4 units do not complete a bucket
    np.testing.assert_allclose(out, [1.0], atol=1e-12)


def test_no_completed_bucket_gives_empty_result():
    out = vpin([2], [3], bucket_size=10, n_buckets=1)
    # total 5 < 10, so there are no completed buckets
    assert out.size == 0


def test_default_window_is_fifty_buckets():
    buy = [10] * 30 + [5] * 30
    sell = [0] * 30 + [5] * 30
    out = vpin(buy, sell, bucket_size=10)
    # full windows start at s = 0..10 and hold (30-s) buckets with imbalance 10
    # value = (30-s)*10 / (50*10) = (30-s)/50
    expected = [(30 - s) / 50 for s in range(11)]
    np.testing.assert_allclose(out[-11:], expected, atol=1e-12)


def test_scaling_volumes_and_bucket_size_leaves_vpin_unchanged():
    out = vpin([1000, 500, 0, 800], [0, 500, 1000, 200], bucket_size=1000, n_buckets=2)
    # (1000+0)/2000 = 0.5; (0+1000)/2000 = 0.5; (1000+600)/2000 = 0.8
    np.testing.assert_allclose(out[-3:], [0.5, 0.5, 0.8], atol=1e-12)


def test_full_window_values_lie_in_unit_interval():
    rng = np.random.default_rng(0)
    buy = rng.integers(0, 20, size=200).astype(float)
    sell = rng.integers(0, 20, size=200).astype(float)
    n = 5
    out = vpin(buy, sell, bucket_size=16.0, n_buckets=n)
    completed = int((buy.sum() + sell.sum()) // 16)
    full = out[-(completed - n + 1):]
    assert np.all(np.isfinite(full))
    assert np.all((full >= 0.0) & (full <= 1.0 + 1e-12))


@pytest.mark.parametrize(
    "buy, sell",
    [
        ([1, 2], [1]),
        ([], []),
        ([-1], [2]),
        ([1], [-2]),
        ([np.nan], [1]),
        ([1], [np.nan]),
        ([np.inf], [1]),
        ([1], [np.inf]),
    ],
)
def test_invalid_volumes_raise(buy, sell):
    with pytest.raises(ValueError):
        vpin(buy, sell, bucket_size=10, n_buckets=1)


@pytest.mark.parametrize("bucket_size", [0, -10])
def test_non_positive_bucket_size_raises(bucket_size):
    with pytest.raises(ValueError):
        vpin([10], [10], bucket_size=bucket_size, n_buckets=1)


@pytest.mark.parametrize("n_buckets", [0, -1])
def test_non_positive_n_buckets_raises(n_buckets):
    with pytest.raises(ValueError):
        vpin([10], [10], bucket_size=10, n_buckets=n_buckets)


# LOOKS WRONG: VPIN is called "Volume-Synchronized Probability of Toxicity", I would expect "Volume-Synchronized Probability of Informed Trading", because that is the name Easley et al. (2012) give it.
# NOT SETTLED: values before N buckets have completed: should they be omitted, returned as NaN, or computed over the shorter window?
