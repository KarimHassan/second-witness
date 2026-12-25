import numpy as np
import pytest

from skrf.network import Network
from skrf.qfactor import Qfactor

F_L = 3.0e9
Q_L = 5000.0
# Noise-free data; the tolerance covers fit convergence and the choice of
# detuning variable (2*(f-f_L)/f_L or f/f_L - f_L/f) at this high Q.
TOL = 2e-3


def make_fitted(res_type, s_v, s_t):
    """Fit an ideal resonator whose Q-circle runs from s_v (detuned) to s_t (tuned)."""
    bw = F_L / Q_L  # 3e9 / 5000 = 600 kHz
    f = np.linspace(F_L - 5 * bw, F_L + 5 * bw, 201)
    t = 2 * (f - F_L) / F_L
    s = s_v + (s_t - s_v) / (1 + 1j * Q_L * t)
    ntwk = Network(f=f, s=s.reshape(-1, 1, 1), z0=50, f_unit="Hz")
    q = Qfactor(ntwk, res_type)
    result = q.fit()
    return q, result


def check(out, diam, s_v, s_t):
    assert out[0] == pytest.approx(diam, abs=TOL)
    assert abs(out[1] - s_v) < TOL
    assert abs(out[2] - s_t) < TOL


def test_returns_list_of_three_items():
    q, _ = make_fitted("reflection", 1.0 + 0j, 0.4 + 0j)
    out = q.Q_circle()
    assert isinstance(out, list)
    assert len(out) == 3


@pytest.mark.parametrize("phase", [0.0, 0.7, np.pi, -2.1])
def test_reflection_unit_detuned_magnitude_default_A(phase):
    s_v = np.exp(1j * phase)
    s_t = 0.4 * s_v
    q, _ = make_fitted("reflection", s_v, s_t)
    # A = |S_V| = 1, so d = |0.4 - 1| * 1 = 0.6
    check(q.Q_circle(), 0.6, s_v, s_t)


def test_reflection_overcoupled_diameter():
    s_v = 1.0 + 0j
    s_t = -0.7 + 0j
    q, _ = make_fitted("reflection", s_v, s_t)
    # A = |S_V| = 1, d = |-0.7 - 1| = 1.7
    check(q.Q_circle(), 1.7, s_v, s_t)


def test_reflection_rotated_circle():
    s_v = 1.0 + 0j
    s_t = 0.5 + 0.3j
    q, _ = make_fitted("reflection", s_v, s_t)
    # d = |(0.5 + 0.3j) - 1| = sqrt(0.25 + 0.09) = sqrt(0.34)
    check(q.Q_circle(), np.sqrt(0.34), s_v, s_t)


def test_reflection_default_A_equals_magnitude_of_S_V():
    s_v = 0.8 * np.exp(0.5j)
    s_t = 0.3 * s_v
    q, _ = make_fitted("reflection", s_v, s_t)
    default = q.Q_circle()
    # A = |S_V| = 0.8
    explicit = q.Q_circle(A=0.8)
    assert default[0] == pytest.approx(explicit[0], abs=TOL)
    assert abs(default[1] - explicit[1]) < 1e-12
    assert abs(default[2] - explicit[2]) < 1e-12


def test_A_does_not_change_reflection_coefficients():
    s_v = 0.9 * np.exp(-1.2j)
    s_t = 0.4 * s_v
    q, _ = make_fitted("reflection", s_v, s_t)
    for a in (0.5, 1.0, 2.0):
        out = q.Q_circle(A=a)
        assert abs(out[1] - s_v) < TOL
        assert abs(out[2] - s_t) < TOL


def test_reflection_method2_unit_A():
    s_v = np.exp(0.3j)
    s_t = -0.2 * s_v
    q, _ = make_fitted("reflection_method2", s_v, s_t)
    # d = |-0.2 - 1| / 1 = 1.2
    check(q.Q_circle(A=1.0), 1.2, s_v, s_t)


def test_transmission_unit_A():
    s_v = 0.01 + 0.005j
    s_t = s_v + 0.5 * np.exp(0.4j)
    q, _ = make_fitted("transmission", s_v, s_t)
    # d = |S_T - S_V| = 0.5, unit scaling
    check(q.Q_circle(A=1.0), 0.5, s_v, s_t)


def test_absorption_unit_A():
    s_v = 1.0 + 0j
    s_t = 0.25 + 0j
    q, _ = make_fitted("absorption", s_v, s_t)
    # d = |0.25 - 1| = 0.75, unit scaling
    check(q.Q_circle(A=1.0), 0.75, s_v, s_t)


def test_explicit_opt_res_matches_stored_solution():
    s_v = 1.0 + 0j
    s_t = 0.4 + 0j
    q, result = make_fitted("reflection", s_v, s_t)
    # d = |0.4 - 1| = 0.6
    check(q.Q_circle(opt_res=result), 0.6, s_v, s_t)
    check(q.Q_circle(), 0.6, s_v, s_t)


def test_explicit_opt_res_is_used_over_stored_solution():
    q_first, _ = make_fitted("reflection", 1.0 + 0j, 0.4 + 0j)
    _, other = make_fitted("reflection", 1.0 + 0j, -0.5 + 0j)
    # d from the supplied solution = |-0.5 - 1| = 1.5
    check(q_first.Q_circle(opt_res=other), 1.5, 1.0 + 0j, -0.5 + 0j)


# LOOKS WRONG: S_V and S_T are described as "Reflection Coefficient", but for 'transmission' and 'absorption' I would expect them to be called transmission coefficients, since the class applies to both kinds of measurement.

# NOT SETTLED: The documentation calls A a "scaling factor" without giving the formula. Is d = |S_T - S_V| / A or |S_T - S_V| * A?
# NOT SETTLED: A=None is only explained for 'reflection'. What value of A is used for 'reflection_method2', 'transmission' and 'absorption'?
