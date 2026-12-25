import numpy as np
import pytest

from src.quantlib.risk import monte_carlo_gbm


def log_increments(paths):
    return np.diff(np.log(paths), axis=1)


def test_default_shape():
    paths = monte_carlo_gbm(100.0, 0.05, 0.2, seed=1)
    # n_paths = 10000, n_steps + 1 = 252 + 1 = 253
    assert isinstance(paths, np.ndarray)
    assert paths.shape == (10000, 253)


def test_custom_shape():
    paths = monte_carlo_gbm(100.0, 0.05, 0.2, n_steps=7, n_paths=13, seed=1)
    # (13, 7 + 1)
    assert paths.shape == (13, 8)


def test_minimum_sizes():
    paths = monte_carlo_gbm(100.0, 0.05, 0.2, n_steps=1, n_paths=1, seed=1)
    # (1, 1 + 1)
    assert paths.shape == (1, 2)
    assert paths[0, 0] == 100.0


def test_first_column_is_exactly_s0():
    paths = monte_carlo_gbm(123.456, 0.1, 0.4, n_steps=5, n_paths=100, seed=2)
    assert np.all(paths[:, 0] == 123.456)


def test_prices_are_positive_and_finite():
    paths = monte_carlo_gbm(1.0, -0.5, 1.5, n_steps=252, n_paths=500, seed=3)
    assert np.all(np.isfinite(paths))
    assert np.all(paths > 0)


def test_zero_volatility_follows_deterministic_path():
    paths = monte_carlo_gbm(100.0, 0.1, 0.0, n_steps=252, n_paths=3, seed=4)
    # S_k = 100 * exp(0.1 * k / 252), k = 0..252
    expected = 100.0 * np.exp(0.1 * np.arange(253) / 252)
    np.testing.assert_allclose(paths, np.tile(expected, (3, 1)), rtol=1e-10)
    # terminal: 100 * exp(0.1) = 110.51709180756477
    np.testing.assert_allclose(paths[:, -1], 110.51709180756477, rtol=1e-10)


def test_zero_volatility_uses_steps_per_year():
    paths = monte_carlo_gbm(
        50.0, 0.12, 0.0, n_steps=6, n_paths=2, seed=4, steps_per_year=12
    )
    # terminal: 50 * exp(0.12 * 6 / 12) = 50 * exp(0.06) = 53.09182732726798
    np.testing.assert_allclose(paths[:, -1], 53.09182732726798, rtol=1e-10)


def test_default_steps_per_year_is_252_when_n_steps_differs():
    paths = monte_carlo_gbm(100.0, 0.1, 0.0, n_steps=126, n_paths=2, seed=4)
    # 100 * exp(0.1 * 126 / 252) = 100 * exp(0.05) = 105.12710963760242
    np.testing.assert_allclose(paths[:, -1], 105.12710963760242, rtol=1e-10)


def test_zero_volatility_negative_drift():
    paths = monte_carlo_gbm(
        200.0, -0.2, 0.0, n_steps=4, n_paths=2, seed=4, steps_per_year=4
    )
    # 200 * exp(-0.2 * 4 / 4) = 200 * exp(-0.2) = 163.74615061559638
    np.testing.assert_allclose(paths[:, -1], 163.74615061559638, rtol=1e-10)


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


def test_s0_scales_paths():
    a = monte_carlo_gbm(1.0, 0.05, 0.2, n_steps=10, n_paths=20, seed=5)
    b = monte_carlo_gbm(250.0, 0.05, 0.2, n_steps=10, n_paths=20, seed=5)
    np.testing.assert_allclose(b, 250.0 * a, rtol=1e-10)


def test_log_increment_moments():
    paths = monte_carlo_gbm(
        100.0, 0.08, 0.3, n_steps=24, n_paths=20000, seed=6, steps_per_year=12
    )
    inc = log_increments(paths)
    # mean: (0.08 - 0.5 * 0.3**2) / 12 = 0.035 / 12 = 0.0029166667
    # std: 0.3 * sqrt(1 / 12) = 0.0866025404
    # N = 480000; 6 standard errors: mean 0.00075, std 0.00053
    assert inc.mean() == pytest.approx(0.0029166667, abs=0.00075)
    assert inc.std() == pytest.approx(0.0866025404, abs=0.00053)


def test_log_increments_are_normal_shaped():
    paths = monte_carlo_gbm(100.0, 0.0, 0.2, n_steps=20, n_paths=20000, seed=7)
    inc = log_increments(paths)
    z = (inc - inc.mean()) / inc.std()
    # normal: skew 0, kurtosis 3; N = 400000,
    # 6 SE: 6*sqrt(6/N) = 0.023, 6*sqrt(24/N) = 0.046
    assert np.mean(z**3) == pytest.approx(0.0, abs=0.024)
    assert np.mean(z**4) == pytest.approx(3.0, abs=0.047)


def test_increments_independent_across_steps_and_paths():
    paths = monte_carlo_gbm(100.0, 0.05, 0.2, n_steps=2, n_paths=50000, seed=8)
    inc = log_increments(paths)
    # independent draws: correlation 0, SE = 1/sqrt(50000) = 0.0045, 6 SE = 0.027
    assert np.corrcoef(inc[:, 0], inc[:, 1])[0, 1] == pytest.approx(0.0, abs=0.027)
    assert np.corrcoef(inc[:-1, 0], inc[1:, 0])[0, 1] == pytest.approx(0.0, abs=0.027)


def test_terminal_expectation():
    paths = monte_carlo_gbm(
        100.0, 0.1, 0.2, n_steps=50, n_paths=100000, seed=9, steps_per_year=50
    )
    # mean: 100 * exp(0.1 * 50 / 50) = 110.517092
    # std: 110.517092 * sqrt(exp(0.04) - 1) = 22.33; SE = 22.33/sqrt(1e5) = 0.0706
    # 6 SE = 0.43
    assert paths[:, -1].mean() == pytest.approx(110.517092, abs=0.43)


def test_terminal_log_distribution_over_two_years():
    paths = monte_carlo_gbm(
        100.0, 0.1, 0.2, n_steps=24, n_paths=100000, seed=10, steps_per_year=12
    )
    total = np.log(paths[:, -1] / 100.0)
    # T = 24/12 = 2; mean: (0.1 - 0.02) * 2 = 0.16; std: 0.2 * sqrt(2) = 0.2828427
    # 6 SE: mean 6*0.2828427/sqrt(1e5) = 0.0054, std 6*0.2828427/sqrt(2e5) = 0.0038
    assert total.mean() == pytest.approx(0.16, abs=0.0054)
    assert total.std() == pytest.approx(0.2828427, abs=0.0038)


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


def test_seed_is_keyword_only():
    with pytest.raises(TypeError):
        monte_carlo_gbm(100.0, 0.05, 0.2, 5, 5, 42)
