import numpy as np
import pytest

from skrf.network import Network
from skrf.qfactor import OptimizedResult, Qfactor

F_L = 1e9
Q_L = 1e4
HALF = F_L / (2 * Q_L)  # 1e9 / 2e4 = 5e4 Hz, where Q_L * t is about +/-1
# At these offsets the exact and approximate forms of t differ by about
# 2.5e-5 in Q_L * t, so ATOL accepts either one.
ATOL = 1e-4


def model(f, m1, m2, m3, m4, q=Q_L, f_l=F_L):
    t = f / f_l - f_l / f
    return m1 + 1j * m2 + (m3 + 1j * m4) / (1 + 1j * q * t)


def make_network():
    f = np.linspace(F_L - 10 * HALF, F_L + 10 * HALF, 201)
    s = model(f, 1.0, 0.0, -0.5, 0.0)
    return Network(f=f, s=s.reshape(-1, 1, 1), f_unit="Hz")


def make_result(m1=0.1, m2=0.2, m3=0.6, m4=-0.4):
    return OptimizedResult(
        Q_L=Q_L, f_L=F_L, m1=m1, m2=m2, m3=m3, m4=m4,
        success=True, method="NLQFIT6",
    )


@pytest.fixture
def qf():
    return Qfactor(make_network(), res_type="reflection")


@pytest.mark.parametrize(
    "f, expected",
    [
        # t = 0: (0.1 + 0.6) + j(0.2 - 0.4) = 0.7 - 0.2j
        (F_L, 0.7 - 0.2j),
        # Q_L*t = 1: (0.6-0.4j)/(1+j) = 0.1-0.5j; plus 0.1+0.2j = 0.2-0.3j
        (F_L + HALF, 0.2 - 0.3j),
        # Q_L*t = -1: (0.6-0.4j)/(1-j) = 0.5+0.1j; plus 0.1+0.2j = 0.6+0.3j
        (F_L - HALF, 0.6 + 0.3j),
    ],
)
def test_fitted_s_known_points(qf, f, expected):
    s = qf.fitted_s(opt_res=make_result(), f=np.array([f]))
    np.testing.assert_allclose(s, [expected], rtol=0, atol=ATOL)


def test_fitted_s_exact_at_resonance(qf):
    # t = 0: (1 + 3) + j(2 + 4) = 4 + 6j
    s = qf.fitted_s(opt_res=make_result(1, 2, 3, 4), f=np.array([F_L]))
    np.testing.assert_allclose(s, [4 + 6j], rtol=1e-12)


def test_fitted_s_zero_resonant_term_is_constant(qf):
    f = np.array([0.9e9, F_L, 1.1e9])
    s = qf.fitted_s(opt_res=make_result(0.3, -0.7, 0.0, 0.0), f=f)
    # m3 = m4 = 0, so S = 0.3 - 0.7j at every frequency
    np.testing.assert_allclose(s, np.full(3, 0.3 - 0.7j), rtol=1e-12)


def test_fitted_s_far_from_resonance_tends_to_offset(qf):
    s = qf.fitted_s(opt_res=make_result(), f=np.array([10 * F_L]))
    # |Q_L*t| > 9e4, so the resonant term is below 0.73/9e4 < 1e-5
    np.testing.assert_allclose(s, [0.1 + 0.2j], rtol=0, atol=2e-5)


def test_fitted_s_returns_array_matching_f(qf):
    f = np.linspace(F_L - HALF, F_L + HALF, 7)
    s = qf.fitted_s(opt_res=make_result(), f=f)
    assert isinstance(s, np.ndarray)
    assert s.shape == (7,)
    assert np.iscomplexobj(s)


def test_fitted_s_default_f_is_network_frequencies(qf):
    res = make_result()
    f = make_network().f
    np.testing.assert_allclose(
        qf.fitted_s(opt_res=res), qf.fitted_s(opt_res=res, f=f), rtol=1e-12
    )


def test_fitted_s_default_opt_res_is_previous_fit(qf):
    res = qf.fit()
    f = np.linspace(F_L - 3 * HALF, F_L + 3 * HALF, 11)
    np.testing.assert_allclose(
        qf.fitted_s(f=f), qf.fitted_s(opt_res=res, f=f), rtol=1e-12
    )


def test_fitted_s_reproduces_fitted_data(qf):
    qf.fit()
    ntwk = make_network()
    # the data are noise-free samples of the documented model
    np.testing.assert_allclose(
        qf.fitted_s(), ntwk.s[:, 0, 0], rtol=0, atol=1e-3
    )


# NOT SETTLED: t is given both as f/f_L - f_L/f and approximately as 2(f - f_L)/f_L; which one does fitted_s evaluate, given that they differ noticeably far from resonance or at low Q_L?
# NOT SETTLED: the documented model has only m1 to m4, while fit accepts a method argument and results may carry further coefficients; how should fitted_s treat such extra terms (e.g. line delay or frequency slope)?
