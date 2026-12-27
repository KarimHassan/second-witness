import numpy as np
import pytest

from filterpy.monte_carlo.resampling import systematic_resample


def _random_weights(seed, n):
    rng = np.random.default_rng(seed)
    w = rng.random(n)
    return w / w.sum()


def _counts(indexes, n):
    return np.bincount(np.asarray(indexes), minlength=n)


@pytest.mark.parametrize("n", [1, 2, 7, 100])
def test_returns_integer_ndarray_of_length_n_with_valid_indexes(n):
    np.random.seed(1)
    result = systematic_resample(_random_weights(n, n))
    assert isinstance(result, np.ndarray)
    assert np.issubdtype(result.dtype, np.integer)
    assert result.shape == (n,)  # one resample per weight, N divisions
    assert result.min() >= 0
    assert result.max() <= n - 1


def test_accepts_plain_list():
    np.random.seed(2)
    result = systematic_resample([0.0, 1.0, 0.0])
    # all probability mass is on index 1, so all 3 samples are 1
    np.testing.assert_array_equal(result, [1, 1, 1])


@pytest.mark.parametrize("n", [1, 2, 4, 8, 64])
def test_uniform_weights_select_each_index_once(n):
    for seed in range(50):
        np.random.seed(seed)
        result = systematic_resample(np.full(n, 1.0 / n))
        # position (u + i)/n, u in [0, 1), lies in [i/n, (i+1)/n), which is index i
        np.testing.assert_array_equal(result, np.arange(n))


@pytest.mark.parametrize("hot", [0, 2, 4])
def test_single_nonzero_weight_takes_every_sample(hot):
    weights = np.zeros(5)
    weights[hot] = 1.0
    for seed in range(20):
        np.random.seed(seed)
        result = systematic_resample(weights)
        # N * w = 5 * 1 = 5 copies of the hot index
        np.testing.assert_array_equal(result, np.full(5, hot))


def test_weights_that_are_multiples_of_one_over_n_give_exact_counts():
    weights = [0.5, 0.25, 0.25, 0.0]
    for seed in range(50):
        np.random.seed(seed)
        result = systematic_resample(weights)
        # positions lie in [0,.25), [.25,.5), [.5,.75), [.75,1)
        # cumulative weights are .5, .75, 1, 1, giving indexes 0, 0, 1, 2
        np.testing.assert_array_equal(result, [0, 0, 1, 2])


def test_two_weights_give_only_possible_outcomes():
    for seed in range(100):
        np.random.seed(seed)
        result = systematic_resample([0.25, 0.75])
        # positions u/2 in [0,.5) and (u+1)/2 in [.5,1)
        # first is index 0 if u/2 < .25, else 1; second is always 1
        assert result.tolist() in ([0, 1], [1, 1])


@pytest.mark.parametrize("seed", range(25))
def test_indexes_are_nondecreasing(seed):
    np.random.seed(seed)
    result = systematic_resample(_random_weights(seed, 30))
    # positions increase by 1/N, so the selected indexes cannot go backwards
    assert np.all(np.diff(result) >= 0)


@pytest.mark.parametrize("seed", range(100))
def test_each_count_is_floor_or_ceil_of_n_times_weight(seed):
    n = 20
    weights = _random_weights(seed, n)
    np.random.seed(seed)
    counts = _counts(systematic_resample(weights), n)
    # an interval of length w holds floor(N*w) or ceil(N*w) points spaced 1/N apart
    assert np.all(counts >= np.floor(n * weights - 1e-9))
    assert np.all(counts <= np.ceil(n * weights + 1e-9))


@pytest.mark.parametrize("seed", range(100))
def test_one_common_offset_explains_all_samples(seed):
    n = 25
    weights = _random_weights(seed, n)
    np.random.seed(seed)
    result = systematic_resample(weights)

    edges = np.concatenate(([0.0], np.cumsum(weights)))
    i = np.arange(n)
    # edges[j] <= (u + i)/N < edges[j+1]  =>  N*edges[j] - i <= u < N*edges[j+1] - i
    lower = max(0.0, np.max(n * edges[result] - i))
    upper = min(1.0, np.min(n * edges[result + 1] - i))
    assert lower <= upper + 1e-9


def test_offset_is_random_between_calls():
    np.random.seed(3)
    outcomes = {tuple(systematic_resample([0.25, 0.75])) for _ in range(200)}
    # u < .5 gives (0, 1) and u >= .5 gives (1, 1), each with probability 1/2
    assert outcomes == {(0, 1), (1, 1)}


def test_mean_counts_match_n_times_weights():
    weights = np.array([0.1, 0.2, 0.3, 0.4])
    trials = 4000
    np.random.seed(4)
    total = np.zeros(4)
    for _ in range(trials):
        total += _counts(systematic_resample(weights), 4)
    # uniform offset gives E[count] = N*w = 4*[.1,.2,.3,.4] = [.4,.8,1.2,1.6]
    np.testing.assert_allclose(total / trials, [0.4, 0.8, 1.2, 1.6], atol=0.05)


# LOOKS WRONG: the summary says "systemic resampling", I would expect "systematic resampling", because that is the name of the method and of the function.

# NOT SETTLED: weights are not said to sum to 1; should unnormalized weights such as [1.0, 3.0] be normalized, rejected, or assumed never to occur?
