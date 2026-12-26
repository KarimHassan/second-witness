import numpy as np
import pytest

from gstools.random.rng import RNG


def normal_ln_pdf(mu, sigma):
    """Log density of N(mu, sigma^2), elementwise, preserving the input shape."""

    def ln_pdf(x):
        x = np.asarray(x, dtype=float)
        return -0.5 * ((x - mu) / sigma) ** 2 - np.log(
            sigma * np.sqrt(2.0 * np.pi)
        )

    return ln_pdf


def exponential_ln_pdf(rate):
    """Log density of Exp(rate), -inf outside the support."""

    def ln_pdf(x):
        x = np.asarray(x, dtype=float)
        return np.where(x >= 0.0, np.log(rate) - rate * x, -np.inf)

    return ln_pdf


@pytest.mark.parametrize("size", [1, 7, 50, 1013])
def test_returns_requested_number_of_samples(size):
    result = RNG(seed=1234).sample_ln_pdf(normal_ln_pdf(0.0, 1.0), size=size)
    # one-dimensional distribution: `size` samples -> shape (size,)
    assert np.shape(result) == (size,)
    assert np.all(np.isfinite(result))


def test_size_none_returns_a_single_sample():
    result = RNG(seed=1234).sample_ln_pdf(normal_ln_pdf(0.0, 1.0))
    # no size given -> one value
    assert np.size(result) == 1
    assert np.all(np.isfinite(result))


@pytest.mark.parametrize("nwalkers, oversampling_factor", [(10, 10), (64, 3)])
def test_walker_and_oversampling_settings_keep_sample_size(
    nwalkers, oversampling_factor
):
    result = RNG(seed=5).sample_ln_pdf(
        normal_ln_pdf(0.0, 1.0),
        size=333,
        nwalkers=nwalkers,
        oversampling_factor=oversampling_factor,
    )
    # the settings change the internal chain, not the requested 333 samples
    assert np.shape(result) == (333,)


def test_normal_distribution_moments_and_probabilities():
    result = np.asarray(
        RNG(seed=20240101).sample_ln_pdf(
            normal_ln_pdf(3.0, 0.5),
            size=20000,
            sample_around=3.0,
            burn_in=200,
        )
    )
    # N(3, 0.5^2): mean = 3
    assert np.mean(result) == pytest.approx(3.0, abs=0.05)
    # standard deviation = 0.5
    assert np.std(result) == pytest.approx(0.5, abs=0.04)
    # P(X < mu) = 0.5
    assert np.mean(result < 3.0) == pytest.approx(0.5, abs=0.04)
    # P(|X - mu| < sigma) = erf(1 / sqrt(2)) = 0.6827
    assert np.mean(np.abs(result - 3.0) < 0.5) == pytest.approx(
        0.6827, abs=0.04
    )


def test_exponential_distribution_support_and_moments():
    result = np.asarray(
        RNG(seed=42).sample_ln_pdf(
            exponential_ln_pdf(2.0), size=20000, burn_in=200
        )
    )
    # density is zero (ln = -inf) for x < 0, so no sample may be negative
    assert np.all(result >= 0.0)
    # mean = 1 / rate = 1 / 2 = 0.5
    assert np.mean(result) == pytest.approx(0.5, abs=0.05)
    # median = ln(2) / rate = 0.6931 / 2 = 0.3466
    assert np.median(result) == pytest.approx(0.3466, abs=0.05)


def test_burn_in_removes_influence_of_distant_starting_point():
    result = np.asarray(
        RNG(seed=8).sample_ln_pdf(
            normal_ln_pdf(0.0, 1.0),
            size=5000,
            sample_around=20.0,
            burn_in=500,
        )
    )
    # the target is N(0, 1) regardless of the start: mean = 0, std = 1
    assert np.mean(result) == pytest.approx(0.0, abs=0.15)
    assert np.std(result) == pytest.approx(1.0, abs=0.15)


def test_same_seed_reproduces_samples():
    first = RNG(seed=99).sample_ln_pdf(normal_ln_pdf(0.0, 1.0), size=100)
    second = RNG(seed=99).sample_ln_pdf(normal_ln_pdf(0.0, 1.0), size=100)
    # identical seed and arguments -> identical random stream
    np.testing.assert_allclose(first, second)


def test_different_seeds_give_different_samples():
    first = RNG(seed=1).sample_ln_pdf(normal_ln_pdf(0.0, 1.0), size=100)
    second = RNG(seed=2).sample_ln_pdf(normal_ln_pdf(0.0, 1.0), size=100)
    assert not np.allclose(first, second)


def test_successive_calls_use_new_random_streams():
    rng = RNG(seed=3)
    first = rng.sample_ln_pdf(normal_ln_pdf(0.0, 1.0), size=100)
    second = rng.sample_ln_pdf(normal_ln_pdf(0.0, 1.0), size=100)
    assert not np.allclose(first, second)


# LOOKS WRONG: `sample_size = max(burn_in, (size/nwalkers)*oversampling_factor)` is stated as a sample count, but I would expect it to be rounded up to an integer, since e.g. size=7 with the defaults gives (7/50)*10 = 1.4 before the max and size=1013 gives 202.6.

# NOT SETTLED: "takes a single argument" does not say whether `ln_pdf` receives one point or an array of walker positions, nor what shape it must return; must a user's function be vectorized?
