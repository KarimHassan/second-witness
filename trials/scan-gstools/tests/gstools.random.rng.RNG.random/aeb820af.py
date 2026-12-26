import numpy as np
import pytest

from gstools.random.rng import RNG

MODES = [False, True]


def _draws(rng, n_streams=3, size=8):
    return np.array([rng.random.random_sample(size) for _ in range(n_streams)])


@pytest.mark.parametrize("seed_sequence", MODES)
def test_random_returns_numpy_randomstate(seed_sequence):
    rng = RNG(seed=1234, seed_sequence=seed_sequence)
    # documented type: numpy.random.RandomState
    assert isinstance(rng.random, np.random.RandomState)


def test_random_returns_randomstate_without_seed():
    # seed=None means a random seed is used, the type is unchanged
    assert isinstance(RNG().random, np.random.RandomState)


@pytest.mark.parametrize("seed_sequence", MODES)
@pytest.mark.parametrize("seed", [0, 1, 1234, 2**31 - 1])
def test_random_is_reproducible_for_equal_seeds(seed, seed_sequence):
    first = _draws(RNG(seed=seed, seed_sequence=seed_sequence))
    second = _draws(RNG(seed=seed, seed_sequence=seed_sequence))
    # same master seed and same order of access -> identical numbers
    np.testing.assert_array_equal(first, second)


@pytest.mark.parametrize("seed_sequence", MODES)
def test_random_successive_accesses_give_different_numbers(seed_sequence):
    draws = _draws(RNG(seed=1234, seed_sequence=seed_sequence))
    # 3 accesses * 8 samples = 24 random doubles, all expected to be distinct
    assert np.unique(draws).size == 24


def test_random_differs_for_distinct_seeds_with_seed_sequence():
    first_draws = np.array(
        [
            RNG(seed=seed, seed_sequence=True).random.random_sample(4)
            for seed in range(200)
        ]
    )
    # 200 distinct seeds without collisions -> 200 distinct rows
    assert np.unique(first_draws, axis=0).shape[0] == 200


def test_random_differs_between_unseeded_generators():
    first = _draws(RNG(seed=None, seed_sequence=True))
    second = _draws(RNG(seed=None, seed_sequence=True))
    # independent random seeds -> different numbers
    assert not np.array_equal(first, second)


@pytest.mark.parametrize("seed_sequence", MODES)
def test_random_does_not_change_master_seed(seed_sequence):
    rng = RNG(seed=42, seed_sequence=seed_sequence)
    _draws(rng)
    # the master seed stays the one given: 42
    assert rng.seed == 42


@pytest.mark.parametrize("seed_sequence", MODES)
def test_random_does_not_touch_numpy_global_state(seed_sequence):
    np.random.seed(7)
    expected = np.random.random_sample(5)  # first 5 global numbers for seed 7
    np.random.seed(7)
    RNG(seed=1234, seed_sequence=seed_sequence).random.random_sample(100)
    # the stream is its own RandomState, so the global one has not advanced
    np.testing.assert_array_equal(np.random.random_sample(5), expected)


@pytest.mark.parametrize("seed_sequence", MODES)
def test_random_stream_provides_uniform_distribution(seed_sequence):
    stream = RNG(seed=2024, seed_sequence=seed_sequence).random
    sample = stream.uniform(2.0, 6.0, size=100000)
    assert sample.shape == (100000,)
    assert sample.min() >= 2.0
    assert sample.max() < 6.0
    # mean = (2 + 6) / 2 = 4
    assert sample.mean() == pytest.approx(4.0, abs=0.03)
    # variance = (6 - 2)**2 / 12 = 4/3
    assert sample.var() == pytest.approx(4.0 / 3.0, abs=0.03)


@pytest.mark.parametrize("seed_sequence", MODES)
def test_random_stream_provides_normal_distribution(seed_sequence):
    stream = RNG(seed=2024, seed_sequence=seed_sequence).random
    sample = stream.normal(loc=3.0, scale=2.0, size=(1000, 100))
    assert sample.shape == (1000, 100)
    # mean = loc = 3
    assert sample.mean() == pytest.approx(3.0, abs=0.05)
    # standard deviation = scale = 2
    assert sample.std() == pytest.approx(2.0, abs=0.05)


# NOT SETTLED: "Get a stream" does not say whether each access creates a new RandomState or returns a shared one, so should two accesses give independent objects?
