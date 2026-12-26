import numpy as np
import pytest

from gstools.covmodel.fit import stick_breaking_uniform

N_SAMPLES = 20000


def _samples(n, seed=12345):
    rng = np.random.default_rng(seed)
    u = rng.random((N_SAMPLES, n - 1))
    return np.array([stick_breaking_uniform(row) for row in u])


@pytest.fixture(scope="module", params=[2, 3, 4, 6])
def simplex_samples(request):
    n = request.param
    return n, _samples(n)


@pytest.mark.parametrize("n", [2, 3, 5, 10, 25])
def test_output_is_ndarray_of_shape_n(n):
    u = np.random.default_rng(n).random(n - 1)
    x = stick_breaking_uniform(u)
    assert isinstance(x, np.ndarray)
    # (n-1) uniform values give n components
    assert x.shape == (n,)


@pytest.mark.parametrize("n", [2, 3, 5, 10, 25])
def test_output_lies_on_simplex(n):
    rng = np.random.default_rng(100 + n)
    for _ in range(100):
        x = stick_breaking_uniform(rng.random(n - 1))
        assert np.all(np.isfinite(x))
        assert np.all(x >= 0.0)
        assert np.all(x <= 1.0)
        # the x_i sum to 1
        assert np.sum(x) == pytest.approx(1.0, abs=1e-12)


@pytest.mark.parametrize("value", [0.001, 0.5, 0.999])
def test_extreme_uniform_values_stay_on_simplex(value):
    x = stick_breaking_uniform(np.full(4, value))
    assert x.shape == (5,)
    assert np.all(x >= 0.0)
    # the x_i sum to 1
    assert np.sum(x) == pytest.approx(1.0, abs=1e-12)


def test_accepts_list_and_tuple_like_array():
    u = [0.2, 0.7, 0.4]
    expected = stick_breaking_uniform(np.array(u))
    np.testing.assert_allclose(stick_breaking_uniform(u), expected)
    np.testing.assert_allclose(stick_breaking_uniform(tuple(u)), expected)


def test_input_is_not_modified():
    u = np.array([0.2, 0.7, 0.4])
    original = u.copy()
    stick_breaking_uniform(u)
    np.testing.assert_array_equal(u, original)


def test_same_input_gives_same_sample():
    u = np.array([0.31, 0.62, 0.93])
    first = stick_breaking_uniform(u)
    second = stick_breaking_uniform(u)
    np.testing.assert_array_equal(first, second)


@pytest.mark.parametrize("u", [0.1, 0.25, 0.8])
def test_one_simplex_is_beta_1_1_transform(u):
    x = stick_breaking_uniform([u])
    # Beta(1, 1) is uniform, so its transform of u is u (or 1 - u by symmetry)
    # and the second component is 1 minus the first
    np.testing.assert_allclose(np.sort(x), sorted([u, 1.0 - u]), atol=1e-12)


def test_marginal_means(simplex_samples):
    n, x = simplex_samples
    # uniform simplex is Dirichlet(1, ..., 1): E[x_i] = 1/n
    expected = 1.0 / n
    # Var[x_i] = (n-1) / (n^2 (n+1))
    std_err = np.sqrt((n - 1) / (n**2 * (n + 1)) / N_SAMPLES)
    np.testing.assert_allclose(x.mean(axis=0), expected, atol=5 * std_err)


def test_second_moments(simplex_samples):
    n, x = simplex_samples
    moments = x.T @ x / N_SAMPLES
    # Dirichlet(1, ..., 1): E[x_i x_j] = 1 / (n (n+1)) for i != j
    expected = np.full((n, n), 1.0 / (n * (n + 1)))
    # E[x_i^2] = 2 / (n (n+1))
    np.fill_diagonal(expected, 2.0 / (n * (n + 1)))
    np.testing.assert_allclose(moments, expected, atol=0.008)


def test_marginal_distributions(simplex_samples):
    n, x = simplex_samples
    upper = np.arange(1, N_SAMPLES + 1) / N_SAMPLES
    lower = np.arange(N_SAMPLES) / N_SAMPLES
    for i in range(n):
        values = np.sort(x[:, i])
        # each marginal is Beta(1, n-1): CDF(t) = 1 - (1-t)^(n-1)
        cdf = 1.0 - (1.0 - values) ** (n - 1)
        distance = max(np.max(upper - cdf), np.max(cdf - lower))
        # Kolmogorov-Smirnov bound: 2.5 / sqrt(20000) = 0.0177
        assert distance < 2.5 / np.sqrt(N_SAMPLES)


@pytest.mark.parametrize(
    "n, t, expected",
    [
        (3, 0.1, 0.49),  # (1 - 3*0.1)^2 = 0.7^2
        (4, 0.1, 0.216),  # (1 - 4*0.1)^3 = 0.6^3
        (6, 0.05, 0.16807),  # (1 - 6*0.05)^5 = 0.7^5
    ],
)
def test_joint_uniformity(n, t, expected):
    x = _samples(n, seed=987)
    # uniform on the simplex: P(all x_i > t) = (1 - n t)^(n-1)
    fraction = np.mean(np.all(x > t, axis=1))
    std_err = np.sqrt(expected * (1 - expected) / N_SAMPLES)
    assert fraction == pytest.approx(expected, abs=5 * std_err)


# NOT SETTLED: the exact map from u to x for n >= 3 (e.g. v_k = 1-(1-u_k)^(1/(n-k)) versus 1-u_k^(1/(n-k)), and the order of the pieces), which should the function use?
