import numpy as np
import pytest
from scipy.special import expit

from gstools.random.rng import RNG


def tri_pdf(x):
    return 2.0 * x


def tri_cdf(x):
    return x**2


def tri_ppf(q):
    return np.sqrt(q)


def exp_pdf(x):
    return 2.0 * np.exp(-2.0 * x)


def exp_cdf(x):
    return 1.0 - np.exp(-2.0 * x)


def exp_ppf(q):
    return -np.log1p(-q) / 2.0


def max_cdf_error(samples, cdf):
    x = np.sort(samples)
    n = x.size
    f = cdf(x)
    upper = np.max(np.arange(1, n + 1) / n - f)
    lower = np.max(f - np.arange(n) / n)
    return max(upper, lower)


@pytest.mark.parametrize(
    "functions",
    [
        {"pdf": tri_pdf},
        {"cdf": tri_cdf},
        {"pdf": tri_pdf, "cdf": tri_cdf},
        {"cdf": tri_cdf, "ppf": tri_ppf},
        {"pdf": tri_pdf, "cdf": tri_cdf, "ppf": tri_ppf},
    ],
    ids=["pdf", "cdf", "pdf_cdf", "cdf_ppf", "all"],
)
def test_triangular_distribution_is_reproduced(functions):
    samples = RNG(seed=12345).sample_dist(size=500, a=0.0, b=1.0, **functions)
    assert isinstance(samples, np.ndarray)
    assert samples.shape == (500,)
    assert np.all((samples >= 0.0) & (samples <= 1.0))
    # DKW bound: P(D > 0.1) <= 2*exp(-2*500*0.1**2) = 9e-5
    assert max_cdf_error(samples, tri_cdf) < 0.1
    # mean = int_0^1 x*2x dx = 2/3; var = 1/2 - 4/9 = 1/18
    # 5 standard errors = 5*sqrt(1/18/500) = 0.053
    assert abs(np.mean(samples) - 2.0 / 3.0) < 0.053


def test_exponential_with_all_functions():
    samples = RNG(seed=2024).sample_dist(
        pdf=exp_pdf, cdf=exp_cdf, ppf=exp_ppf, size=20000, a=0.0
    )
    assert samples.shape == (20000,)
    assert np.all(samples >= 0.0)
    # mean = 1/rate = 0.5; 5 standard errors = 5*0.5/sqrt(20000) = 0.018
    assert abs(np.mean(samples) - 0.5) < 0.018
    # std = 1/rate = 0.5
    assert abs(np.std(samples) - 0.5) < 0.03
    # DKW bound: 2*exp(-2*20000*0.02**2) = 2e-7
    assert max_cdf_error(samples, exp_cdf) < 0.02


def test_support_keywords_are_forwarded():
    def cdf(x):
        return (x - 2.0) / 3.0

    samples = RNG(seed=7).sample_dist(cdf=cdf, size=500, a=2.0, b=5.0)
    assert np.all((samples >= 2.0) & (samples <= 5.0))
    # mean = (2+5)/2 = 3.5; 5 standard errors = 5*sqrt(9/12/500) = 0.194
    assert abs(np.mean(samples) - 3.5) < 0.194
    assert max_cdf_error(samples, cdf) < 0.1


def test_unbounded_support_from_cdf_only():
    samples = RNG(seed=99).sample_dist(cdf=expit, size=500)
    assert samples.shape == (500,)
    assert np.all(np.isfinite(samples))
    # logistic: median 0, so both signs occur
    assert np.any(samples < 0.0) and np.any(samples > 0.0)
    assert max_cdf_error(samples, expit) < 0.1


@pytest.mark.parametrize(
    "functions",
    [{"pdf": tri_pdf}, {"cdf": tri_cdf}, {"cdf": tri_cdf, "ppf": tri_ppf}],
    ids=["pdf", "cdf", "cdf_ppf"],
)
def test_size_none_returns_float(functions):
    sample = RNG(seed=1).sample_dist(a=0.0, b=1.0, **functions)
    assert isinstance(sample, float)
    assert 0.0 <= sample <= 1.0


def test_same_seed_gives_same_samples():
    kwargs = {"cdf": exp_cdf, "ppf": exp_ppf, "size": 50, "a": 0.0}
    first = RNG(seed=31415).sample_dist(**kwargs)
    second = RNG(seed=31415).sample_dist(**kwargs)
    np.testing.assert_allclose(first, second)


def test_different_seeds_give_different_samples():
    kwargs = {"cdf": exp_cdf, "ppf": exp_ppf, "size": 50, "a": 0.0}
    first = RNG(seed=1).sample_dist(**kwargs)
    second = RNG(seed=2).sample_dist(**kwargs)
    assert not np.allclose(first, second)


# LOOKS WRONG: "At least pdf or cdf needs to be given", I would expect ppf alone to be sufficient too, because a percent point function fully defines the distribution and allows inverse transform sampling.
