import numpy as np
import pytest

from skrf.frequency import Frequency
from skrf.network import Network
from skrf.qfactor import Qfactor

F_L = 1e9  # true loaded resonant frequency [Hz]
Q_L = 1000.0  # true loaded Q-factor

# (res_type, detuned term S_D, resonant term d)
CASES = [
    ("transmission", 0.0, 0.2),
    ("reflection", 1.0, -0.5),
    ("reflection_method2", 1.0, -0.5),
    ("absorption", 1.0, -0.5),
]


def model(f, s_d, d, f_l=F_L, q_l=Q_L):
    # Ideal single resonance: S = S_D + d / (1 + j*Q_L*2*(f - f_L)/f_L)
    return s_d + d / (1 + 2j * q_l * (f - f_l) / f_l)


def make_qfactor(res_type, s_d, d, f_l=F_L, q_l=Q_L):
    freq = Frequency(0.997, 1.003, 201, unit="GHz")
    s = model(freq.f, s_d, d, f_l, q_l).reshape(-1, 1, 1)
    ntwk = Network(frequency=freq, s=s)
    return Qfactor(ntwk, res_type=res_type), ntwk


@pytest.mark.parametrize("res_type,s_d,d", CASES)
def test_returns_one_port_network_on_original_frequency(res_type, s_d, d):
    qf, ntwk = make_qfactor(res_type, s_d, d)
    qf.fit()

    out = qf.fitted_network()

    assert isinstance(out, Network)
    assert out.nports == 1
    assert out.s.shape == (201, 1, 1)  # 201 input points, 1 port
    np.testing.assert_allclose(out.f, ntwk.f, rtol=1e-12)
    assert out.frequency.unit == ntwk.frequency.unit


@pytest.mark.parametrize("res_type,s_d,d", CASES)
def test_fitted_response_reproduces_noiseless_resonance(res_type, s_d, d):
    qf, ntwk = make_qfactor(res_type, s_d, d)
    qf.fit()

    out = qf.fitted_network()

    # Data are an exact resonance, so the fitted response must match them
    np.testing.assert_allclose(out.s[:, 0, 0], ntwk.s[:, 0, 0], rtol=0, atol=1e-3)


@pytest.mark.parametrize(
    "res_type,s_d,d,expected",
    [
        # f = f_L -/+ f_L/(2*Q_L) = 0.9995, 1.0, 1.0005 GHz, so t*Q_L = -1, 0, +1
        # 0.2/(1-j) = 0.1+0.1j; 0.2/1 = 0.2; 0.2/(1+j) = 0.1-0.1j
        ("transmission", 0.0, 0.2, [0.1 + 0.1j, 0.2, 0.1 - 0.1j]),
        # 1-0.5/(1-j) = 0.75-0.25j; 1-0.5 = 0.5; 1-0.5/(1+j) = 0.75+0.25j
        ("reflection", 1.0, -0.5, [0.75 - 0.25j, 0.5, 0.75 + 0.25j]),
    ],
)
def test_custom_frequency_gives_expected_values(res_type, s_d, d, expected):
    qf, _ = make_qfactor(res_type, s_d, d)
    qf.fit()
    freq = Frequency(0.9995, 1.0005, 3, unit="GHz")

    out = qf.fitted_network(frequency=freq)

    # 0.9995 GHz, midpoint 1.0 GHz, 1.0005 GHz
    np.testing.assert_allclose(out.f, [999.5e6, 1000e6, 1000.5e6], rtol=1e-12)
    np.testing.assert_allclose(out.s[:, 0, 0], expected, rtol=0, atol=1e-3)


def test_custom_frequency_in_other_unit_and_outside_fit_span():
    qf, _ = make_qfactor("transmission", 0.0, 0.2)
    qf.fit()
    freq = Frequency(990, 1010, 5, unit="MHz")

    out = qf.fitted_network(frequency=freq)

    # step = (1010 - 990)/4 = 5 MHz
    f_hz = np.array([990e6, 995e6, 1000e6, 1005e6, 1010e6])
    np.testing.assert_allclose(out.f, f_hz, rtol=1e-12)
    # |S| at 1000 MHz = 0.2; at 995/1005 MHz: 0.2/sqrt(1 + 10**2) = 0.0199;
    # at 990/1010 MHz: 0.2/sqrt(1 + 20**2) = 0.00999
    np.testing.assert_allclose(
        np.abs(out.s[:, 0, 0]),
        [0.00999, 0.0199, 0.2, 0.0199, 0.00999],
        rtol=0,
        atol=1e-3,
    )


def test_none_opt_res_uses_previous_solution():
    qf, _ = make_qfactor("transmission", 0.0, 0.2)
    res = qf.fit()

    implicit = qf.fitted_network()
    explicit = qf.fitted_network(opt_res=res)

    np.testing.assert_allclose(implicit.s, explicit.s, rtol=1e-12)


def test_explicit_opt_res_works_without_own_fit():
    fitted, ntwk = make_qfactor("transmission", 0.0, 0.2)
    res = fitted.fit()
    unfitted, _ = make_qfactor("transmission", 0.0, 0.2)

    out = unfitted.fitted_network(opt_res=res)

    np.testing.assert_allclose(out.s[:, 0, 0], ntwk.s[:, 0, 0], rtol=0, atol=1e-3)


def test_explicit_opt_res_takes_precedence_over_stored_solution():
    qf_a, _ = make_qfactor("transmission", 0.0, 0.2)
    qf_a.fit()
    qf_b, ntwk_b = make_qfactor("transmission", 0.0, 0.4, f_l=1.0005e9, q_l=800.0)
    res_b = qf_b.fit()

    out = qf_a.fitted_network(opt_res=res_b)

    # Must follow resonance B (d=0.4, f_L=1.0005 GHz, Q_L=800), not A
    np.testing.assert_allclose(out.s[:, 0, 0], ntwk_b.s[:, 0, 0], rtol=0, atol=1e-3)


def test_network_matches_fitted_s():
    qf, _ = make_qfactor("reflection", 1.0, -0.5)
    res = qf.fit()
    freq = Frequency(0.998, 1.002, 41, unit="GHz")

    out = qf.fitted_network(opt_res=res, frequency=freq)
    expected = qf.fitted_s(opt_res=res, f=freq.f)

    np.testing.assert_allclose(out.s[:, 0, 0], np.ravel(expected), rtol=1e-12)


# NOT SETTLED: the reference impedance of the returned Network is not stated; should it copy the z0 of the input Network (e.g. 75 ohm) or use the default 50 ohm?
