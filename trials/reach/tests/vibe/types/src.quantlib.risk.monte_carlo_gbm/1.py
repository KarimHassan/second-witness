import numpy as np
import pytest

from src.quantlib.risk import monte_carlo_gbm


def test_shape_is_paths_by_steps_plus_one():
    paths = monte_carlo_gbm(100.0, 0.05, 0.2, n_steps=7, n_paths=13, seed=1)
    assert isinstance(paths, np.ndarray)
    assert paths.shape == (13, 8)  # (n_paths, n_steps + 1) = (13, 7 + 1)


def test_default_shape():
    paths = monte_carlo_gbm(100.0, 0.05, 0.2, seed=1)
    assert paths.shape == (10000, 253)  # 10000 paths, 252 trading days + 1


def test_minimum_sizes():
    paths = monte_carlo_gbm(100.0, 0.05, 0.2, n_steps=1, n_paths=1, seed=1)
    assert paths.shape == (1, 2)  # 1 path, 1 step + initial column
    assert paths[0, 0] == 100.0


def test_first_column_is_exactly_s0():
    s0 = 123.456789
    paths = monte_carlo_gbm(s0, 0.3, 0.8, n_steps=5, n_paths=100, seed=2)
    assert np.all(paths[:, 0] == s0)


def test_prices_are_positive_and_finite():
    paths = monte_carlo_gbm(1.0, -0.5, 1.5, n_steps=100, n_paths=500, seed=3)
    assert np.all(np.isfinite(paths))
    assert np.all(paths > 0)


@pytest.mark.parametrize("mu", [0.1, 0.0, -0.25])
def test_zero_sigma_is_deterministic_exponential(mu):
    paths = monte_carlo_gbm(
        50.0, mu, 0.0, n_steps=10, n_paths=4, seed=4, steps_per_year=20
    )
    # sigma = 0: price after k steps = 50 * exp(mu * k / 20), k = 0..10
    expected = 50.0 * np.exp(mu * np.arange(11) / 20)
    np.testing.assert_allclose(paths, np.tile(expected, (4, 1)), rtol=1e-12)


def test_zero_sigma_default_year_is_252_steps():
    paths = monte_carlo_gbm(100.0, 0.1, 0.0, n_paths=2, seed=5)
    # T = 252 / 252 = 1, so terminal = 100 * exp(0.1) = 110.51709180756477
    np.testing.assert_allclose(paths[:, -1], 110.51709180756477, rtol=1e-12)


def test_default_steps_per_year_with_other_n_steps():
    paths = monte_carlo_gbm(100.0, 0.1, 0.0, n_steps=126, n_paths=2, seed=5)
    # T = 126 / 252 = 0.5, so terminal = 100 * exp(0.05) = 105.12710963760242
    np.testing.assert_allclose(paths[:, -1], 105.12710963760242, rtol=1e-12)


def test_same_seed_reproduces():
    a = monte_carlo_gbm(100.0, 0.05, 0.2, n_steps=20, n_paths=50, seed=42)
    b = monte_carlo_gbm(100.0, 0.05, 0.2, n_steps=20, n_paths=50, seed=42)
    np.testing.assert_array_equal(a, b)


def test_different_seeds_differ():
    a = monte_carlo_gbm(100.0, 0.05, 0.2, n_steps=20, n_paths=50, seed=1)
    b = monte_carlo_gbm(100.0, 0.05, 0.2, n_steps=20, n_paths=50, seed=2)
    assert not np.array_equal(a, b)


def test_no_seed_is_not_reproducible():
    a = monte_carlo_gbm(100.0, 0.05, 0.2, n_steps=20, n_paths=50)
    b = monte_carlo_gbm(100.0, 0.05, 0.2, n_steps=20, n_paths=50)
    assert not np.array_equal(a, b)


def test_seed_is_keyword_only():
    with pytest.raises(TypeError):
        monte_carlo_gbm(100.0, 0.05, 0.2, 10, 10, 42)


def test_prices_scale_with_s0():
    a = monte_carlo_gbm(1.0, 0.05, 0.3, n_steps=15, n_paths=30, seed=6)
    b = monte_carlo_gbm(250.0, 0.05, 0.3, n_steps=15, n_paths=30, seed=6)
    np.testing.assert_allclose(b, 250.0 * a, rtol=1e-12)


def test_log_increment_moments():
    paths = monte_carlo_gbm(100.0, 0.1, 0.2, n_steps=50, n_paths=20000, seed=7)
    increments = np.diff(np.log(paths), axis=1)
    # mean = (0.1 - 0.5 * 0.2**2) / 252 = 0.08 / 252 = 0.000317460
    # std = 0.2 / sqrt(252) = 0.012598816
    # N = 1e6, so SE(mean) = 1.26e-5 and SE(std) = 8.9e-6
    assert increments.mean() == pytest.approx(0.000317460, abs=6.5e-5)
    assert increments.std() == pytest.approx(0.012598816, abs=5e-5)


def test_increments_are_standard_normal_shaped():
    paths = monte_carlo_gbm(100.0, 0.1, 0.2, n_steps=50, n_paths=20000, seed=8)
    increments = np.diff(np.log(paths), axis=1)
    z = (increments - 0.000317460) / 0.012598816  # moments derived above
    # normal: P(|Z| < 1) = 0.682689, P(|Z| < 2) = 0.954500
    assert np.mean(np.abs(z) < 1) == pytest.approx(0.682689, abs=0.003)
    assert np.mean(np.abs(z) < 2) == pytest.approx(0.954500, abs=0.0015)


def test_increments_independent_across_steps_and_paths():
    paths = monte_carlo_gbm(100.0, 0.05, 0.3, n_steps=2, n_paths=100000, seed=9)
    inc = np.diff(np.log(paths), axis=1)
    # independent draws: correlation 0, SE = 1 / sqrt(1e5) = 0.0032
    assert abs(np.corrcoef(inc[:, 0], inc[:, 1])[0, 1]) < 0.016
    assert abs(np.corrcoef(inc[:-1, 0], inc[1:, 0])[0, 1]) < 0.016


def test_terminal_expectation():
    paths = monte_carlo_gbm(
        100.0, 0.1, 0.2, n_steps=12, n_paths=100000, seed=10, steps_per_year=12
    )
    # E = 100 * exp(0.1 * 12 / 12) = 110.517092
    # sd = E * sqrt(exp(0.04) - 1) = 22.33, SE = 22.33 / sqrt(1e5) = 0.0706
    assert paths[:, -1].mean() == pytest.approx(110.517092, abs=0.36)


def test_terminal_log_distribution_over_two_years():
    paths = monte_carlo_gbm(
        100.0, 0.1, 0.6, n_steps=24, n_paths=100000, seed=11, steps_per_year=12
    )
    log_return = np.log(paths[:, -1] / 100.0)
    # T = 24 / 12 = 2
    # mean = (0.1 - 0.5 * 0.36) * 2 = -0.16
    # std = 0.6 * sqrt(2) = 0.848528, SE(mean) = 0.0027, SE(std) = 0.0019
    assert log_return.mean() == pytest.approx(-0.16, abs=0.014)
    assert log_return.std() == pytest.approx(0.848528, abs=0.01)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"s0": 0.0},
        {"s0": -1.0},
        {"sigma": -0.1},
        {"n_steps": 0},
        {"n_paths": 0},
        {"steps_per_year": 0},
        {"n_steps": -1},
        {"n_paths": -1},
        {"steps_per_year": -1},
    ],
)
def test_invalid_inputs_raise(kwargs):
    args = {"s0": 100.0, "mu": 0.05, "sigma": 0.2, "n_steps": 5, "n_paths": 5}
    args.update(kwargs)
    with pytest.raises(ValueError):
        monte_carlo_gbm(**args)
