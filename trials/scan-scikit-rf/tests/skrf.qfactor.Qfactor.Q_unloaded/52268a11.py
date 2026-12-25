import numpy as np
import pytest

from skrf.network import Network
from skrf.qfactor import Qfactor

# Test data come from ideal equivalent-circuit resonators with a chosen Q0.
# beta is the coupling factor of one port, t = 2 (f - f0) / f0, and
# 1/Q_L = 1/Q0 + 1/Q_external.
F0 = 1e9
Q0 = 1000.0


def make_network(f, s):
    return Network(f=f, s=s.reshape(-1, 1, 1), z0=50, f_unit="Hz")


def resonator(q_l):
    # 201 points covering +/- 2 loaded bandwidths around F0
    f = np.linspace(F0 - 2 * F0 / q_l, F0 + 2 * F0 / q_l, 201)
    t = 2 * (f - F0) / F0
    return f, 1 / (1 + 1j * q_l * t)


def reflection(beta, scale=1.0 + 0j):
    # One port, lossless coupling: Q_L = Q0 / (1 + beta)
    # S11 = scale * (-1 + (2 beta / (1 + beta)) / (1 + j Q_L t))
    q_l = Q0 / (1 + beta)
    f, res = resonator(q_l)
    s = scale * (-1 + 2 * beta / (1 + beta) * res)
    return make_network(f, s), q_l


def transmission(beta):
    # Two equal ports: Q_L = Q0 / (1 + 2 beta)
    # S21 = (2 beta / (1 + 2 beta)) / (1 + j Q_L t)
    q_l = Q0 / (1 + 2 * beta)
    f, res = resonator(q_l)
    return make_network(f, 2 * beta / (1 + 2 * beta) * res), q_l


def absorption(beta):
    # Notch resonator coupled to a matched through line: Q_L = Q0 / (1 + beta)
    # S21 = 1 - (beta / (1 + beta)) / (1 + j Q_L t)
    q_l = Q0 / (1 + beta)
    f, res = resonator(q_l)
    return make_network(f, 1 - beta / (1 + beta) * res), q_l


def fitted(ntwk, res_type, method="NLQFIT6"):
    q = Qfactor(ntwk, res_type=res_type)
    result = q.fit(method=method)
    return q, result


@pytest.mark.parametrize("method", ["NLQFIT6", "NLQFIT7"])
@pytest.mark.parametrize("beta", [0.2, 0.5, 0.8])
def test_reflection_recovers_q0(beta, method):
    ntwk, q_l = reflection(beta)
    q, res = fitted(ntwk, "reflection", method)
    assert res.Q_L == pytest.approx(q_l, rel=1e-3)
    # Q0 = Q_L (1 + beta) = [1000 / (1 + beta)] (1 + beta) = 1000
    assert q.Q_unloaded() == pytest.approx(1000.0, rel=1e-3)


def test_reflection_default_a_uses_detuned_magnitude():
    # 0.8 amplitude and 0.7 rad phase give |S_V| = |0.8 exp(0.7j) (-1)| = 0.8
    ntwk, _ = reflection(0.5, scale=0.8 * np.exp(0.7j))
    q, _ = fitted(ntwk, "reflection")
    # A = None uses |S_V|, so the scale drops out and Q0 = 1000
    assert q.Q_unloaded() == pytest.approx(1000.0, rel=1e-3)


def test_reflection_explicit_a_equal_to_detuned_magnitude():
    ntwk, _ = reflection(0.5, scale=0.8 + 0j)
    q, _ = fitted(ntwk, "reflection")
    # A = |S_V| = 0.8 is the same as the default, so Q0 = 1000
    assert q.Q_unloaded(A=0.8) == pytest.approx(1000.0, rel=1e-3)


@pytest.mark.parametrize("beta", [0.1, 0.5, 2.0])
def test_transmission_recovers_q0(beta):
    ntwk, q_l = transmission(beta)
    q, res = fitted(ntwk, "transmission")
    assert res.Q_L == pytest.approx(q_l, rel=1e-3)
    # Calibrated data, so A = 1.
    # Q0 = Q_L (1 + 2 beta) = [1000 / (1 + 2 beta)] (1 + 2 beta) = 1000
    assert q.Q_unloaded(A=1.0) == pytest.approx(1000.0, rel=1e-3)


@pytest.mark.parametrize("beta", [0.2, 1.0, 3.0])
def test_absorption_recovers_q0(beta):
    ntwk, q_l = absorption(beta)
    q, res = fitted(ntwk, "absorption")
    assert res.Q_L == pytest.approx(q_l, rel=1e-3)
    # Calibrated through line, so A = 1.
    # Q0 = Q_L (1 + beta) = [1000 / (1 + beta)] (1 + beta) = 1000
    assert q.Q_unloaded(A=1.0) == pytest.approx(1000.0, rel=1e-3)


def test_explicit_opt_res_matches_stored_solution():
    ntwk, _ = reflection(0.5)
    q, res = fitted(ntwk, "reflection")
    # both refer to the same fit; expected Q0 = (1000 / 1.5) * 1.5 = 1000
    assert q.Q_unloaded(opt_res=res) == pytest.approx(q.Q_unloaded())
    assert q.Q_unloaded(opt_res=res) == pytest.approx(1000.0, rel=1e-3)


def test_opt_res_from_another_instance_is_used():
    ntwk, _ = reflection(0.5)
    _, res = fitted(ntwk, "reflection")
    other = Qfactor(ntwk, res_type="reflection")
    # no fit on `other`; the supplied solution gives Q0 = 1000
    assert other.Q_unloaded(opt_res=res) == pytest.approx(1000.0, rel=1e-3)


def test_returns_float():
    ntwk, _ = reflection(0.5)
    q, _ = fitted(ntwk, "reflection")
    assert isinstance(q.Q_unloaded(), float)


# NOT SETTLED: No formula is given for Q0 with 'reflection_method2' (so its value is not tested); which equations and coupling-loss model should it follow?
# NOT SETTLED: For 'transmission' and 'absorption', what value does A=None take, and does a non-unit A multiply or divide the measured magnitude?
