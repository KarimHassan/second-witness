import numpy as np
import pytest
from scipy import stats

from gstools.random.tools import dist_gen


# Triangular-shaped density on [0, 1]:
# pdf(x) = 2x, cdf(x) = x^2, ppf(q) = sqrt(q)
def tri_pdf(x):
    return 2.0 * x


def tri_cdf(x):
    return x**2


def tri_ppf(q):
    return np.sqrt(q)


# Standard logistic distribution on the whole real line
def logistic_pdf(x):
    return 0.25 / np.cosh(x / 2.0) ** 2


def logistic_cdf(x):
    return 0.5 * (1.0 + np.tanh(x / 2.0))


X = np.array([0.2, 0.5, 0.8])
PDF_X = np.array([0.4, 1.0, 1.6])  # 2*0.2, 2*0.5, 2*0.8
CDF_X = np.array([0.04, 0.25, 0.64])  # 0.2^2, 0.5^2, 0.8^2
Q = np.array([0.04, 0.25, 0.64])
PPF_Q = np.array([0.2, 0.5, 0.8])  # sqrt(0.04), sqrt(0.25), sqrt(0.64)

COMBINATIONS = [
    {"pdf_in": tri_pdf},
    {"cdf_in": tri_cdf},
    {"pdf_in": tri_pdf, "cdf_in": tri_cdf},
    {"pdf_in": tri_pdf, "ppf_in": tri_ppf},
    {"cdf_in": tri_cdf, "ppf_in": tri_ppf},
    {"pdf_in": tri_pdf, "cdf_in": tri_cdf, "ppf_in": tri_ppf},
]


@pytest.mark.parametrize("funcs", COMBINATIONS)
def test_returns_rv_continuous(funcs):
    dist = dist_gen(a=0.0, b=1.0, **funcs)
    assert isinstance(dist, stats.rv_continuous)


@pytest.mark.parametrize("funcs", COMBINATIONS)
def test_pdf_values(funcs):
    dist = dist_gen(a=0.0, b=1.0, **funcs)
    np.testing.assert_allclose(dist.pdf(X), PDF_X, rtol=1e-5)


@pytest.mark.parametrize("funcs", COMBINATIONS)
def test_cdf_values(funcs):
    dist = dist_gen(a=0.0, b=1.0, **funcs)
    np.testing.assert_allclose(dist.cdf(X), CDF_X, rtol=1e-6)


@pytest.mark.parametrize("funcs", COMBINATIONS)
def test_ppf_values(funcs):
    dist = dist_gen(a=0.0, b=1.0, **funcs)
    np.testing.assert_allclose(dist.ppf(Q), PPF_Q, rtol=1e-6)


@pytest.mark.parametrize("funcs", COMBINATIONS)
def test_scalar_input(funcs):
    dist = dist_gen(a=0.0, b=1.0, **funcs)
    assert dist.pdf(0.3) == pytest.approx(0.6, rel=1e-5)  # 2*0.3
    assert dist.cdf(0.3) == pytest.approx(0.09, rel=1e-6)  # 0.3^2
    assert dist.ppf(0.09) == pytest.approx(0.3, rel=1e-6)  # sqrt(0.09)


@pytest.mark.parametrize("funcs", COMBINATIONS)
def test_values_outside_support(funcs):
    dist = dist_gen(a=0.0, b=1.0, **funcs)
    outside = np.array([-0.5, 1.5])
    # no density outside [0, 1]
    np.testing.assert_allclose(dist.pdf(outside), [0.0, 0.0])
    # no mass below 0, all mass below 1.5
    np.testing.assert_allclose(dist.cdf(outside), [0.0, 1.0])


@pytest.mark.parametrize("funcs", COMBINATIONS)
def test_mean_and_variance(funcs):
    dist = dist_gen(a=0.0, b=1.0, **funcs)
    # E[X] = int_0^1 x*2x dx = 2/3
    assert dist.mean() == pytest.approx(2.0 / 3.0, rel=1e-4)
    # E[X^2] = int_0^1 x^2*2x dx = 1/2; Var = 1/2 - 4/9 = 1/18
    assert dist.var() == pytest.approx(1.0 / 18.0, rel=1e-3)


def test_supplied_ppf_is_used():
    calls = []

    def recording_ppf(q):
        calls.append(q)
        return np.sqrt(q)

    dist = dist_gen(cdf_in=tri_cdf, ppf_in=recording_ppf, a=0.0, b=1.0)
    calls.clear()
    assert dist.ppf(0.49) == pytest.approx(0.7)  # sqrt(0.49)
    assert calls


def test_name_is_forwarded():
    dist = dist_gen(pdf_in=tri_pdf, a=0.0, b=1.0, name="triangle_test")
    assert dist.name == "triangle_test"


def test_support_bounds_are_forwarded():
    dist = dist_gen(pdf_in=tri_pdf, a=0.0, b=1.0)
    assert dist.a == 0.0
    assert dist.b == 1.0
    np.testing.assert_allclose(dist.support(), (0.0, 1.0))


def test_loc_and_scale():
    dist = dist_gen(
        pdf_in=tri_pdf, cdf_in=tri_cdf, ppf_in=tri_ppf, a=0.0, b=1.0
    )
    # z = (2.0 - 1.0) / 4.0 = 0.25
    # pdf = 2*0.25 / 4 = 0.125
    assert dist.pdf(2.0, loc=1.0, scale=4.0) == pytest.approx(0.125)
    # cdf = 0.25^2 = 0.0625
    assert dist.cdf(2.0, loc=1.0, scale=4.0) == pytest.approx(0.0625)
    # ppf = 1 + 4*sqrt(0.25) = 3
    assert dist.ppf(0.25, loc=1.0, scale=4.0) == pytest.approx(3.0)


def test_random_samples_follow_distribution():
    dist = dist_gen(
        pdf_in=tri_pdf, cdf_in=tri_cdf, ppf_in=tri_ppf, a=0.0, b=1.0
    )
    sample = dist.rvs(size=4000, random_state=np.random.RandomState(1234))
    assert sample.shape == (4000,)
    assert np.all((sample >= 0.0) & (sample <= 1.0))
    # mean = 2/3; standard error = sqrt(1/18 / 4000) = 0.0037
    assert np.mean(sample) == pytest.approx(2.0 / 3.0, abs=0.02)
    # P(X <= 0.5) = 0.5^2 = 0.25; standard error = 0.0068
    assert np.mean(sample <= 0.5) == pytest.approx(0.25, abs=0.035)


@pytest.mark.parametrize(
    "funcs",
    [
        {"pdf_in": logistic_pdf},
        {"cdf_in": logistic_cdf},
        {"pdf_in": logistic_pdf, "cdf_in": logistic_cdf},
    ],
)
def test_unbounded_distribution(funcs):
    dist = dist_gen(**funcs)
    # pdf(0) = e^0 / (1 + e^0)^2 = 1/4
    assert dist.pdf(0.0) == pytest.approx(0.25, rel=1e-5)
    # cdf(1) = 1 / (1 + e^-1) = 0.7310585786
    assert dist.cdf(1.0) == pytest.approx(0.7310585786, rel=1e-6)
    # cdf(-1) = 1 - 0.7310585786 = 0.2689414214
    assert dist.cdf(-1.0) == pytest.approx(0.2689414214, rel=1e-6)
    # ppf(0.75) = ln(0.75 / 0.25) = ln(3) = 1.0986122887
    assert dist.ppf(0.75) == pytest.approx(1.0986122887, rel=1e-6)


def test_neither_pdf_nor_cdf_raises():
    with pytest.raises(Exception):
        dist_gen()


def test_only_ppf_raises():
    with pytest.raises(Exception):
        dist_gen(ppf_in=tri_ppf)


# LOOKS WRONG: pdf_in is called the "Probability distribution function", I would expect "Probability density function", because "distribution function" usually means the CDF, which is the separate cdf_in.
