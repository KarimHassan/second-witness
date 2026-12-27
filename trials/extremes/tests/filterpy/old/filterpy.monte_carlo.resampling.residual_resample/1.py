import numpy as np
import pytest

from filterpy.monte_carlo.resampling import residual_resample


def counts_of(indexes, n):
    return np.bincount(np.asarray(indexes), minlength=n)


def test_returns_integer_ndarray_of_length_n():
    np.random.seed(0)
    result = residual_resample(np.array([0.5, 0.25, 0.125, 0.125]))
    assert isinstance(result, np.ndarray)
    assert np.issubdtype(result.dtype, np.integer)
    assert result.shape == (4,)  # N = len(weights) = 4


def test_accepts_plain_list():
    np.random.seed(0)
    result = residual_resample([0.5, 0.5])
    # N*w = [1, 1], so one copy of each and nothing remains
    assert counts_of(result, 2).tolist() == [1, 1]


def test_fully_deterministic_case():
    result = residual_resample(np.array([0.5, 0.25, 0.25, 0.0]))
    # N*w = [4*0.5, 4*0.25, 4*0.25, 4*0] = [2, 1, 1, 0]
    assert counts_of(result, 4).tolist() == [2, 1, 1, 0]


def test_uniform_weights_select_each_once():
    n = 8
    result = residual_resample(np.full(n, 1.0 / n))
    # N*w = 8*0.125 = 1 for every particle
    assert counts_of(result, n).tolist() == [1] * n


def test_all_weight_on_one_particle():
    result = residual_resample(np.array([0.0, 0.0, 1.0, 0.0, 0.0]))
    # N*w = 5*1 = 5 copies of index 2
    assert result.tolist() == [2, 2, 2, 2, 2]


@pytest.mark.parametrize("seed", range(50))
def test_integer_parts_kept_and_remainder_from_residuals(seed):
    np.random.seed(seed)
    result = residual_resample(np.array([0.5, 0.25, 0.125, 0.125]))
    counts = counts_of(result, 4)
    # N*w = [2, 1, 0.5, 0.5]; int parts [2, 1, 0, 0], 1 slot remains.
    # Residuals [0, 0, 0.5, 0.5], so the slot goes to index 2 or 3.
    assert counts[0] == 2
    assert counts[1] == 1
    assert counts[2] + counts[3] == 1


@pytest.mark.parametrize("seed", range(50))
def test_random_weights_get_at_least_integer_part(seed):
    rng = np.random.RandomState(seed)
    weights = rng.rand(20)
    weights /= weights.sum()
    np.random.seed(seed)
    result = residual_resample(weights)
    assert result.shape == (20,)
    assert result.min() >= 0
    assert result.max() < 20
    # each particle i gets at least int(N*w_i) = int(20*w_i) copies
    assert np.all(counts_of(result, 20) >= (20 * weights).astype(int))


@pytest.mark.parametrize("seed", range(50))
def test_zero_weight_particle_never_selected(seed):
    np.random.seed(seed)
    result = residual_resample(np.array([0.0, 0.375, 0.0, 0.625]))
    counts = counts_of(result, 4)
    # N*w = [0, 1.5, 0, 2.5]; int parts [0, 1, 0, 2], 1 slot remains
    assert counts[0] == 0
    assert counts[2] == 0
    assert counts[1] >= 1
    assert counts[3] >= 2
    assert counts.sum() == 4


def test_mean_counts_are_proportional_to_weights():
    np.random.seed(12345)
    weights = np.array([0.4375, 0.3125, 0.1875, 0.0625])
    trials = 4000
    total = np.zeros(4)
    for _ in range(trials):
        total += counts_of(residual_resample(weights), 4)
    # resampling in proportion to the weights: E[count] = N*w
    # = [4*0.4375, 4*0.3125, 4*0.1875, 4*0.0625] = [1.75, 1.25, 0.75, 0.25]
    np.testing.assert_allclose(total / trials, [1.75, 1.25, 0.75, 0.25], atol=0.06)

# NOT SETTLED: the documentation does not say whether weights must already sum to 1; should unnormalized weights be normalized, rejected or used as given?
# NOT SETTLED: "a standard resampling algorithm" does not name the method for the remainder; should it be multinomial, stratified or systematic?
