import numpy as np
import pytest

from skrf.network import Network
from skrf.qfactor import OptimizedResult, Qfactor

F_L = 1.0002e9  # true loaded resonant frequency [Hz], off the centre of the sweep
Q_L = 1000.0  # true loaded Q-factor
BW = F_L / Q_L  # 1.0002e9 / 1000 = 1.0002e6 Hz
F = np.linspace(F_L - 3.2e6, F_L + 2.8e6, 201)

# Synthetic data: S = S_D + K / (1 + j*Q_L*t), t = 2*(f - F_L)/F_L
# This is the high-Q resonator circle. Q_L = 1000 keeps the difference from
# other forms of t (such as f/F_L - F_L/f) far below the tolerances used.
Q_RTOL = 5e-3  # 1000 * 5e-3 = +/- 5
F_ATOL = 0.02 * BW  # 0.02 * 1.0002e6 = about 2.0e4 Hz

CASES = {
    # res_type: (S_D, K)
    "transmission": (0.0, 0.3 * np.exp(0.4j)),  # peak, |S(F_L)| = 0.3
    "reflection": (1.0, -0.6),  # dip, S(F_L) = 1 - 0.6 = 0.4
    "reflection_method2": (1.0, -1.5),  # large loop, S(F_L) = 1 - 1.5 = -0.5
    "absorption": (1.0, -0.7),  # dip, S(F_L) = 1 - 0.7 = 0.3
}


def make_s(res_type, f=F, f_l=F_L, q_l=Q_L):
    s_d, k = CASES[res_type]
    t = 2 * (f - f_l) / f_l
    return s_d + k / (1 + 1j * q_l * t)


def make_qfactor(s, res_type, f=F, **kwargs):
    ntwk = Network(f=f, s=s.reshape(-1, 1, 1), z0=50, f_unit="Hz")
    return Qfactor(ntwk, res_type, **kwargs)


def check_values(res, f_l=F_L, q_l=Q_L, q_rtol=Q_RTOL, f_atol=F_ATOL):
    assert res.success
    assert res.Q_L == pytest.approx(q_l, rel=q_rtol)
    assert res.f_L == pytest.approx(f_l, abs=f_atol)


@pytest.mark.parametrize("res_type", list(CASES))
def test_default_fit_recovers_parameters(res_type):
    res = make_qfactor(make_s(res_type), res_type).fit()
    assert isinstance(res, OptimizedResult)
    check_values(res)  # expected Q_L = 1000, f_L = 1.0002e9 Hz
    assert res.method == "NLQFIT6"


@pytest.mark.parametrize("method", ["NLQFIT6", "NLQFIT7", "NLQFIT8"])
@pytest.mark.parametrize("res_type", list(CASES))
def test_each_method_recovers_parameters(method, res_type):
    res = make_qfactor(make_s(res_type), res_type).fit(method=method)
    check_values(res)  # expected Q_L = 1000, f_L = 1.0002e9 Hz
    assert res.method == method


@pytest.mark.parametrize("method, count", [("NLQFIT6", 6), ("NLQFIT7", 7), ("NLQFIT8", 8)])
def test_result_holds_finite_coefficients(method, count):
    res = make_qfactor(make_s("reflection"), "reflection").fit(method=method)
    for i in range(1, count + 1):  # m1 .. m<count>
        assert np.isfinite(res[f"m{i}"])


@pytest.mark.parametrize("loop_plan", ["f", "c", "fc", "fwc", "fwfwc"])
def test_loop_plans_recover_parameters(loop_plan):
    # noise-free data: every valid plan, given good starting values, finds the truth
    q = make_qfactor(make_s("transmission"), "transmission", Q_L0=950, f_L0=F_L + 5e4)
    res = q.fit(loop_plan=loop_plan)
    check_values(res)  # expected Q_L = 1000, f_L = 1.0002e9 Hz


def test_longer_loop_plan_performs_more_iterations():
    s = make_s("reflection")
    short = make_qfactor(s, "reflection").fit(loop_plan="f")
    long = make_qfactor(s, "reflection").fit(loop_plan="fwfwc")
    assert short.number_iterations >= 1  # 'f' is one fit
    assert long.number_iterations > short.number_iterations  # f, f, then repeated fit


@pytest.mark.parametrize("method", ["NLQFIT6", "NLQFIT7", "NLQFIT8"])
def test_fit_overwrites_q_and_f(method):
    q = make_qfactor(make_s("transmission"), "transmission", Q_L0=700, f_L0=F_L + 3e5)
    res = q.fit(method=method)
    assert q.Q_L == pytest.approx(res.Q_L)
    assert q.f_L == pytest.approx(res.f_L)
    assert q.Q_L == pytest.approx(1000, rel=Q_RTOL)  # true value, not the 700 guess
    assert q.f_L == pytest.approx(1.0002e9, abs=F_ATOL)  # not the guess 1.0005e9


def test_result_attributes_match_keys():
    res = make_qfactor(make_s("absorption"), "absorption").fit()
    for key in ("Q_L", "f_L", "success", "method", "number_iterations"):
        assert key in res.keys()
        assert res[key] == getattr(res, key)


@pytest.mark.parametrize("q_true", [100.0, 10000.0])
def test_other_q_values(q_true):
    bw = F_L / q_true  # 1.0002e7 Hz for Q=100, 1.0002e5 Hz for Q=10000
    f = np.linspace(F_L - 3 * bw, F_L + 3 * bw, 201)
    s = make_s("transmission", f=f, q_l=q_true)
    res = make_qfactor(s, "transmission", f=f).fit()
    # Q=100 is less narrow-band, so allow 2 % for the choice of t
    check_values(res, q_l=q_true, q_rtol=0.02, f_atol=0.02 * bw)


def test_nlqfit7_with_short_line():
    tau = 1e-9  # phase change across the 6 MHz sweep: 2*pi*6e6*1e-9 = 0.038 rad
    s = make_s("reflection") * np.exp(-2j * np.pi * (F - F_L) * tau)
    res = make_qfactor(s, "reflection").fit(method="NLQFIT7")
    check_values(res, q_rtol=0.01)  # expected Q_L = 1000 within 10


def test_nlqfit8_with_frequency_dependent_leakage():
    t = 2 * (F - F_L) / F_L  # spans about -0.0064 to 0.0056
    s = make_s("transmission") + (2.0 + 1.0j) * t  # leakage up to about 0.014
    res = make_qfactor(s, "transmission").fit(method="NLQFIT8")
    check_values(res, q_rtol=0.01)  # expected Q_L = 1000 within 10


# NOT SETTLED: number_iterations has no stated counting rule; does it count every 'f' step and each repeat within 'c', or only the convergence repeats?
