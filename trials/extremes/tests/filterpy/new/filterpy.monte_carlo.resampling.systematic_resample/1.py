import numpy as np
import pytest

from filterpy.monte_carlo.resampling import systematic_resample


def assert_counts_within_one(weights, indexes):
    w = np.asarray(weights, dtype=float)
    n = len(w)
    counts = np.bincount(indexes, minlength=n)
    assert len(counts) == n
    assert counts.sum() == n
    # N evenly spaced points put floor(N*w) or ceil(N*w) points in a width w
    assert np.all(counts >= np.floor(n * w - 1e-9))
    assert np.all(counts <= np.ceil(n * w + 1e-9))


def assert_single_offset(weights, indexes):
    w = np.asarray(weights, dtype=float)
    n = len(w)
    upper = np.cumsum(w)
    lower = upper - w
    i = np.arange(n)
    # position (u + i)/N lies in [lower[j], upper[j]) for j = indexes[i],
    # so u lies in [N*lower[j] - i, N*upper[j] - i) for every i
    u_min = max(0.0, np.max(n * lower[indexes] - i))
    u_max = min(1.0, np.min(n * upper[indexes] - i))
    assert u_min < u_max + 1e-9


def test_returns_integer_ndarray_of_length_n():
    result = systematic_resample([0.1, 0.2, 0.3, 0.4])
    assert isinstance(result, np.ndarray)
    assert np.issubdtype(result.dtype, np.integer)
    assert result.shape == (4,)


def test_uniform_weights_select_each_index_once():
    for _ in range(100):
        # (u + i)/4 lies in [i/4, (i+1)/4), so index i
        result = systematic_resample([0.25, 0.25, 0.25, 0.25])
        np.testing.assert_array_equal(result, [0, 1, 2, 3])


def test_weights_that_are_multiples_of_one_over_n():
    for _ in range(100):
        # N*w = 2, 1, 1, 0 copies
        result = systematic_resample([0.5, 0.25, 0.25, 0.0])
        np.testing.assert_array_equal(result, [0, 0, 1, 2])


@pytest.mark.parametrize("hot", [0, 1, 2, 3])
def test_all_weight_on_one_index(hot):
    weights = np.zeros(4)
    weights[hot] = 1.0
    # N*1 = 4 copies of the only weighted index
    np.testing.assert_array_equal(systematic_resample(weights), [hot] * 4)


def test_single_weight():
    # N = 1, the only index is 0
    np.testing.assert_array_equal(systematic_resample([1.0]), [0])


def test_counts_and_spacing_for_random_weights():
    rng = np.random.default_rng(1234)
    for n in (2, 3, 7, 20, 101):
        for _ in range(50):
            weights = rng.random(n)
            weights /= weights.sum()
            result = systematic_resample(weights)
            assert result.shape == (n,)
            assert np.all(np.diff(result) >= 0)
            assert_counts_within_one(weights, result)
            assert_single_offset(weights, result)


def test_offset_is_random_with_correct_frequency():
    np.random.seed(0)
    trials = 4000
    zero_first = 0
    for _ in range(trials):
        result = systematic_resample([0.125, 0.875])
        # positions u/2 and (u+1)/2; the second is >= 0.5 > 0.125, so index 1
        assert result[1] == 1
        zero_first += int(result[0] == 0)
    # index 0 is first when u/2 < 0.125, i.e. u < 0.25
    assert abs(zero_first / trials - 0.25) < 0.05


def test_very_small_weights_among_ordinary_ones():
    # N*w = 2e-12, 2, 2e-12, about 2 for the four entries
    weights = [5e-13, 0.5, 5e-13, 0.5 - 1e-12]
    result = systematic_resample(weights)
    assert_counts_within_one(weights, result)
    assert_single_offset(weights, result)


def test_second_call_after_changing_weights_in_place():
    weights = np.array([1.0, 0.0, 0.0, 0.0])
    # 4*1 = 4 copies of index 0
    np.testing.assert_array_equal(systematic_resample(weights), [0, 0, 0, 0])
    weights[0] = 0.0
    weights[3] = 1.0
    # 4*1 = 4 copies of index 3
    np.testing.assert_array_equal(systematic_resample(weights), [3, 3, 3, 3])


def test_second_call_with_different_length():
    # N = 4, one copy each
    np.testing.assert_array_equal(systematic_resample([0.25] * 4), [0, 1, 2, 3])
    # N = 2, one copy each
    np.testing.assert_array_equal(systematic_resample([0.5] * 2), [0, 1])


# LOOKS WRONG: "systemic resampling" is stated, I would expect "systematic resampling", because that is the method's name and matches the function name.

# NOT SETTLED: whether weights must sum to 1; should unnormalized weights be normalized, rejected, or treated some other way?
