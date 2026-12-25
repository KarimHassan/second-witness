import numpy as np
import pytest

from src.quantlib.risk import monte_carlo_gbm


def test_default_shape():
    paths = monte_carlo_gbm(100.0, 0.05, 0.2, seed=1)
    # defaults: n_paths = 10000, n_steps = 252, so columns = 252 + 1 = 253
    assert isinstance(paths, np.ndarray)
    assert paths.shape == (10000, 253)


def test_custom_shape():
    paths = monte_carlo_gbm(100.0, 0.05, 0.2, n_steps=7, n_paths=3, seed=1)
    # (n_paths, n_steps + 1) = (3, 7 + 1)
    assert paths.shape == (3, 8)


def test_minimum_sizes():
    paths = monte_carlo_gbm(100.0, 0.05, 0.2, n_steps=1, n_paths=1, seed=1)
    # (1, 1 + 1)
    assert paths.shape == (1, 2)
    assert paths[0, 0] == 100.0


def test_first_column_is_exactly_s0():
    paths = monte_carlo_gbm(123.456, 0.05, 0.3, n_steps=5, n_paths=100, seed=2)
    assert np.all(paths[:, 0] == 123.456)


def test_prices_are_positive_and_finite():
    paths = monte_carlo_gbm(1.0, -0.5, 1.5, n_steps=100, n_paths=500, seed=3)
    # s0 times an exponential is always positive
    assert np.all(np.isfinite(paths))
    assert np.all(paths > 0)


@pytest.mark.parametrize("mu", [0.10, 0.0, -0.20])
def test_zero_sigma_is_deterministic_path(mu):
    paths = monte_carlo_gbm(50.0, mu, 0.0, n_steps=10, n_paths=4, seed=4)
    # sigma = 0: S_k = 50 * exp(mu * k / 252), k = 0..10
    expected = 50.0 * np.exp(mu * np.arange(11) / 252)
    np.testing.assert_allclose(paths, np.tile(expected, (4, 1)), rtol=1e-12)


def test_zero_sigma_custom_steps_per_year():
    paths = monte_carlo_gbm(
        200.0, 0.12, 0.0, n_steps=24, n_paths=2, steps_per_year=12, seed=5
    )
    # terminal = 200 * exp(0.12 * 24 / 12) = 200 * exp(0.24)
    np.testing.assert_allclose(paths[:, -1], 200.0 * np.exp(0.24), rtol=1e-12)
    # first step = 200 * exp(0.12 / 12) = 200 * exp(0.01)
    np.testing.assert_allclose(paths[:, 1], 200.0 * np.exp(0.01), rtol=1e-12)


def test_same_seed_reproduces():
    a = monte_carlo_gbm(100.0, 0.05, 0.2, n_steps=20, n_paths=50, seed=42)
    b = monte_carlo_gbm(100.0, 0.05, 0.2, n_steps=20, n_paths=50, seed=42)
    np.testing.assert_array_equal(a, b)


def test_different_seeds_differ():
    a = monte_carlo_gbm(100.0, 0.05, 0.2, n_steps=20, n_paths=50, seed=1)
    b = monte_carlo_gbm(100.0, 0.05, 0.2, n_steps=20, n_paths=50, seed=2)
    assert not np.array_equal(a, b)


def test_no_seed_draws_fresh_entropy():
    a = monte_carlo_gbm(100.0, 0.05, 0.2, n_steps=20, n_paths=50)
    b = monte_carlo_gbm(100.0, 0.05, 0.2, n_steps=20, n_paths=50)
    assert not np.array_equal(a, b)


def test_seed_is_keyword_only():
    with pytest.raises(TypeError):
        monte_carlo_gbm(100.0, 0.05, 0.2, 10, 10, 42)


def test_log_increment_mean_and_std():
    paths = monte_carlo_gbm(100.0, 0.10, 0.40, seed=6)
    steps = np.diff(np.log(paths), axis=1)
    # mean = (0.10 - 0.5 * 0.16) / 252 = 0.02 / 252
    # std = 0.40 / sqrt(252) = 0.025198
    # N = 10000 * 252 = 2.52e6, SE of mean = 0.025198 / sqrt(N) = 1.6e-5
    assert steps.mean() == pytest.approx(0.02 / 252, abs=8e-5)
    # relative SE of std = 1 / sqrt(2N) = 4.5e-4
    assert steps.std() == pytest.approx(0.40 / np.sqrt(252), rel=0.003)


def test_log_increments_are_normal():
    paths = monte_carlo_gbm(100.0, 0.05, 0.3, n_steps=50, n_paths=20000, seed=7)
    steps = np.diff(np.log(paths), axis=1).ravel()
    z = (steps - steps.mean()) / steps.std()
    # standard normal: third moment 0, fourth moment 3
    # N = 1e6: SE = sqrt(6/N) = 0.0024 and sqrt(24/N) = 0.0049
    assert np.mean(z**3) == pytest.approx(0.0, abs=0.015)
    assert np.mean(z**4) == pytest.approx(3.0, abs=0.03)


def test_steps_and_paths_are_uncorrelated():
    paths = monte_carlo_gbm(100.0, 0.05, 0.3, n_steps=2, n_paths=100000, seed=8)
    steps = np.diff(np.log(paths), axis=1)
    # independent draws: correlation 0, SE about 1 / sqrt(1e5) = 0.0032
    assert abs(np.corrcoef(steps[:, 0], steps[:, 1])[0, 1]) < 0.016
    assert abs(np.corrcoef(steps[:-1, 0], steps[1:, 0])[0, 1]) < 0.016


def test_terminal_expectation_and_log_distribution():
    paths = monte_carlo_gbm(
        100.0, 0.08, 0.20, n_steps=12, n_paths=200000, steps_per_year=12, seed=9
    )
    terminal = paths[:, -1]
    # E = 100 * exp(0.08 * 12 / 12) = 108.3287
    # SD = E * sqrt(exp(0.04) - 1) = 21.88, SE = 21.88 / sqrt(2e5) = 0.049
    assert terminal.mean() == pytest.approx(100.0 * np.exp(0.08), abs=0.25)
    log_ret = np.log(terminal / 100.0)
    # mean = (0.08 - 0.5 * 0.04) * 1 = 0.06, SE = 0.2 / sqrt(2e5) = 0.00045
    assert log_ret.mean() == pytest.approx(0.06, abs=0.0023)
    # std = 0.20 * sqrt(1) = 0.20
    assert log_ret.std() == pytest.approx(0.20, rel=0.01)


@pytest.mark.parametrize("s0", [0.0, -1.0])
def test_nonpositive_s0_raises(s0):
    with pytest.raises(ValueError):
        monte_carlo_gbm(s0, 0.05, 0.2, n_steps=5, n_paths=5)


def test_negative_sigma_raises():
    with pytest.raises(ValueError):
        monte_carlo_gbm(100.0, 0.05, -0.1, n_steps=5, n_paths=5)


@pytest.mark.parametrize("name", ["n_steps", "n_paths", "steps_per_year"])
@pytest.mark.parametrize("value", [0, -1])
def test_counts_below_one_raise(name, value):
    kwargs = {"n_steps": 5, "n_paths": 5, "steps_per_year": 252}
    kwargs[name] = value
    with pytest.raises(ValueError):
        monte_carlo_gbm(100.0, 0.05, 0.2, **kwargs)
