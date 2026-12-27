import numpy as np
import pytest

from filterpy.monte_carlo.resampling import systematic_resample


def _counts(indexes, n):
    return np.bincount(np.asarray(indexes), minlength=n)


def _assert_single_offset(weights, indexes):
    # Sample i sits at (u + i)/N, with one offset u in [0, 1) shared by all i.
    # It selects j when c[j-1] <= (u + i)/N < c[j], where c is the cumulative sum,
    # so N*c[j-1] - i <= u < N*c[j] - i. All N intervals must overlap.
    w = np.asarray(weights, dtype=float)
    n = len(w)
    edges = np.concatenate(([0.0], np.cumsum(w)))
    i = np.arange(n)
    idx = np.asarray(indexes)
    low = max(0.0, np.max(n * edges[idx] - i))
    high = min(1.0, np.min(n * edges[idx + 1] - i))
    assert low < high + 1e-9


def _random_weights(seed, n):
    w = np.random.default_rng(seed).random(n)
    return w / w.sum()


@pytest.mark.parametrize("n", [1, 2, 5, 16, 101])
def test_returns_integer_array_of_length_n(n):
    np.random.seed(0)
    result = systematic_resample(_random_weights(n, n))
    assert isinstance(result, np.ndarray)
    assert result.shape == (n,)
    assert np.issubdtype(result.dtype, np.integer)
    assert result.min() >= 0
    assert result.max() <= n - 1


def test_accepts_plain_list():
    np.random.seed(1)
    result = systematic_resample([0.25, 0.25, 0.25, 0.25])
    # each division of width 1/4 holds one sample: indexes 0, 1, 2, 3
    np.testing.assert_array_equal(result, [0, 1, 2, 3])


@pytest.mark.parametrize("n", [1, 2, 4, 8, 64])
def test_uniform_weights_keep_every_particle(n):
    for seed in range(20):
        np.random.seed(seed)
        result = systematic_resample(np.full(n, 1.0 / n))
        # sample i lies in [i/n, (i+1)/n), which belongs to index i
        np.testing.assert_array_equal(result, np.arange(n))


@pytest.mark.parametrize("hot", [0, 2, 4])
def test_all_weight_on_one_particle(hot):
    weights = np.zeros(5)
    weights[hot] = 1.0
    for seed in range(20):
        np.random.seed(seed)
        # every sample position falls in the only interval with nonzero width
        np.testing.assert_array_equal(systematic_resample(weights), [hot] * 5)


def test_integer_multiples_of_one_over_n_give_exact_counts():
    weights = [0.5, 0.25, 0.25, 0.0]
    for seed in range(50):
        np.random.seed(seed)
        result = systematic_resample(weights)
        # N*w = 4*[0.5, 0.25, 0.25, 0] = [2, 1, 1, 0]
        np.testing.assert_array_equal(result, [0, 0, 1, 2])


def test_counts_are_floor_or_ceil_of_n_times_weight():
    for seed in range(200):
        n = 2 + seed % 30
        weights = _random_weights(seed, n)
        np.random.seed(seed)
        counts = _counts(systematic_resample(weights), n)
        # evenly spaced points 1/N apart put floor(N*w) or ceil(N*w) in width w
        assert np.all(counts >= np.floor(n * weights - 1e-9))
        assert np.all(counts <= np.ceil(n * weights + 1e-9))


def test_indexes_are_nondecreasing():
    for seed in range(50):
        np.random.seed(seed)
        result = systematic_resample(_random_weights(seed, 25))
        # sample positions increase with i, so the selected indexes cannot fall
        assert np.all(np.diff(result) >= 0)


def test_result_is_consistent_with_one_shared_offset():
    for seed in range(300):
        n = 2 + seed % 20
        weights = _random_weights(seed, n)
        np.random.seed(seed)
        _assert_single_offset(weights, systematic_resample(weights))


def test_offset_is_random_and_selection_is_proportional():
    np.random.seed(12345)
    trials = 4000
    first_is_zero = 0
    for _ in range(trials):
        result = systematic_resample([0.25, 0.75])
        # positions u/2 and (u+1)/2: the second is >= 0.5, so it selects 1;
        # the first selects 0 only when u/2 < 0.25, i.e. u < 0.5
        assert result[1] == 1
        first_is_zero += int(result[0] == 0)
    # P(u < 0.5) = 0.5; standard error = sqrt(0.25/4000) = 0.0079
    assert abs(first_is_zero / trials - 0.5) < 0.05


def test_does_not_modify_weights():
    weights = np.array([0.1, 0.2, 0.3, 0.4])
    original = weights.copy()
    np.random.seed(3)
    systematic_resample(weights)
    np.testing.assert_array_equal(weights, original)


# LOOKS WRONG: "every sample is exactly 1/N apart", I would expect this to say the sampling positions are 1/N apart, because the returned indexes can repeat or skip values.
# LOOKS WRONG: "systemic resampling", I would expect "systematic resampling", because that is the method's name and matches the function name.

# NOT SETTLED: whether weights must already sum to 1; should the function normalize unnormalized weights, or is that the caller's responsibility?
