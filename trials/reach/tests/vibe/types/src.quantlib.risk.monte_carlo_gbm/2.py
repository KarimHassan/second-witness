import numpy as np
import pytest

from src.quantlib.risk import monte_carlo_gbm


def test_shape_follows_n_paths_and_n_steps():
    paths = monte_carlo_gbm(100.0, 0.05, 0.2, n_steps=7, n_paths=13, seed=1)
    assert isinstance(paths, np.ndarray)
    # (n_paths, n_steps + 1) = (13, 8)
    assert paths.shape == (13, 8)


def test_default_shape():
    paths = monte_carlo_gbm(100.0, 0.05, 0.2, seed=1)
    # n_paths = 10000, n_steps + 1 = 252 + 1 = 253
    assert paths.shape == (10000, 253)


def test_minimum_sizes():
    paths = monte_carlo_gbm(
        100.0, 0.05, 0.2, n_steps=1, n_paths=1, steps_per_year=1, seed=1
    )
    # (1, 1 + 1)
    assert paths.shape == (1, 2)


def test_first_column_is_exactly_s0():
    s0 = 123.456
    paths = monte_carlo_gbm(s0, 0.1, 0.3, n_steps=5, n_paths=100, seed=2)
    assert np.all(paths[:, 0] == s0)


def test_prices_are_positive_and_finite():
    paths = monte_carlo_gbm(1.0, -0.5, 1.5, n_steps=50, n_paths=1000, seed=3)
    assert np.all(np.isfinite(paths))
    assert np.all(paths > 0)


@pytest.mark.parametrize("mu", [0.12, 0.0, -0.3])
def test_zero_sigma_is_deterministic_compounding(mu):
    paths = monte_carlo_gbm(
        50.0, mu, 0.0, n_steps=6, n_paths=4, steps_per_year=12, seed=4
    )
    # S_k = 50 * exp(mu * k / 12), k = 0..6
    expected = 50.0 * np.exp(mu * np.arange(7) / 12)
    np.testing.assert_allclose(paths, np.tile(expected, (4, 1)), rtol=1e-12)


def test_default_steps_per_year_is_252():
    paths = monte_carlo_gbm(100.0, 0.1, 0.0, n_paths=2, seed=5)
    # one step: 100 * exp(0.1 / 252)
    np.testing.assert_allclose(paths[:, 1], 100.0 * np.exp(0.1 / 252), rtol=1e-12)
    # 252 steps = 1 year: 100 * exp(0.1)
    np.testing.assert_allclose(paths[:, -1], 100.0 * np.exp(0.1), rtol=1e-10)


def test_total_return_over_two_years_with_zero_sigma():
    paths = monte_carlo_gbm(
        80.0, 0.07, 0.0, n_steps=104, n_paths=3, steps_per_year=52, seed=6
    )
    total_return = paths[:, -1] / paths[:, 0] - 1
    # exp(0.07 * 104 / 52) - 1 = exp(0.14) - 1
    np.testing.assert_allclose(total_return, np.exp(0.14) - 1, rtol=1e-10)


def test_same_seed_reproduces_paths():
    a = monte_carlo_gbm(100.0, 0.05, 0.2, n_steps=10, n_paths=50, seed=7)
    b = monte_carlo_gbm(100.0, 0.05, 0.2, n_steps=10, n_paths=50, seed=7)
    np.testing.assert_array_equal(a, b)


def test_different_seeds_give_different_paths():
    a = monte_carlo_gbm(100.0, 0.05, 0.2, n_steps=10, n_paths=50, seed=7)
    b = monte_carlo_gbm(100.0, 0.05, 0.2, n_steps=10, n_paths=50, seed=8)
    assert not np.array_equal(a[:, 1:], b[:, 1:])


def test_no_seed_is_not_reproducible():
    a = monte_carlo_gbm(100.0, 0.05, 0.2, n_steps=10, n_paths=50)
    b = monte_carlo_gbm(100.0, 0.05, 0.2, n_steps=10, n_paths=50, seed=None)
    assert not np.array_equal(a[:, 1:], b[:, 1:])


def test_seed_is_keyword_only():
    with pytest.raises(TypeError):
        monte_carlo_gbm(100.0, 0.05, 0.2, 10, 10, 42)


def test_paths_scale_linearly_with_s0():
    a = monte_carlo_gbm(1.0, 0.05, 0.2, n_steps=10, n_paths=50, seed=9)
    b = monte_carlo_gbm(250.0, 0.05, 0.2, n_steps=10, n_paths=50, seed=9)
    # S_t is proportional to s0, so b = 250 * a
    np.testing.assert_allclose(b, 250.0 * a, rtol=1e-10)


def test_log_step_mean_std_and_normality():
    paths = monte_carlo_gbm(
        100.0, 0.5, 0.4, n_steps=8, n_paths=100000, steps_per_year=4, seed=10
    )
    steps = np.diff(np.log(paths), axis=1)
    # dt = 1/4; mean = (0.5 - 0.5 * 0.4**2) * 0.25 = 0.42 * 0.25 = 0.105
    assert steps.mean() == pytest.approx(0.105, abs=0.0012)
    np.testing.assert_allclose(steps.mean(axis=0), 0.105, atol=0.0035)
    # std = 0.4 * sqrt(0.25) = 0.2
    assert steps.std() == pytest.approx(0.2, abs=0.001)
    np.testing.assert_allclose(steps.std(axis=0), 0.2, atol=0.0025)
    z = (steps - 0.105) / 0.2
    # standard normal: E[Z**3] = 0, E[Z**4] = 3
    assert np.mean(z**3) == pytest.approx(0.0, abs=0.025)
    assert np.mean(z**4) == pytest.approx(3.0, abs=0.06)


def test_log_steps_are_uncorrelated_across_time():
    paths = monte_carlo_gbm(
        100.0, 0.05, 0.3, n_steps=5, n_paths=100000, steps_per_year=5, seed=11
    )
    corr = np.corrcoef(np.diff(np.log(paths), axis=1), rowvar=False)
    # independent draws give an identity correlation matrix (SE ~ 0.0032)
    np.testing.assert_allclose(corr, np.eye(5), atol=0.018)


def test_terminal_distribution():
    paths = monte_carlo_gbm(
        100.0, 0.1, 0.2, n_steps=12, n_paths=200000, steps_per_year=12, seed=12
    )
    terminal = paths[:, -1]
    # E[S_T] = 100 * exp(0.1 * 12 / 12) = 110.517; SE about 0.05
    assert terminal.mean() == pytest.approx(100.0 * np.exp(0.1), abs=0.25)
    log_return = np.log(terminal / 100.0)
    # mean = (0.1 - 0.5 * 0.2**2) * 1 = 0.08
    assert log_return.mean() == pytest.approx(0.08, abs=0.0025)
    # std = 0.2 * sqrt(1) = 0.2
    assert log_return.std() == pytest.approx(0.2, abs=0.002)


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
        {"steps_per_year": -252},
    ],
)
def test_invalid_inputs_raise_value_error(kwargs):
    args = {"s0": 100.0, "mu": 0.05, "sigma": 0.2, "n_steps": 5, "n_paths": 5}
    args.update(kwargs)
    with pytest.raises(ValueError):
        monte_carlo_gbm(**args)
