import numpy as np
import pytest

from skrf.network import Network
from skrf.qfactor import Qfactor


def make_qfactor(f_L, Q_L, res_type, f_unit="Hz", mult=1.0):
    """Fit a noiseless synthetic resonator with known f_L [Hz] and Q_L."""
    half_span = 5 * f_L / Q_L
    f = np.linspace(f_L - half_span, f_L + half_span, 401)
    t = 2 * (f - f_L) / f_L
    resonance = 1 / (1 + 1j * Q_L * t)
    if res_type == "transmission":
        s = 0.5 * resonance  # peak of magnitude 0.5 at f_L
    else:
        s = -1 + (2 / 3) * resonance  # dip to magnitude 1/3 at f_L
    ntwk = Network(f=f / mult, s=s.reshape(-1, 1, 1), f_unit=f_unit)
    q = Qfactor(ntwk, res_type=res_type)
    q.fit()
    return q


@pytest.mark.parametrize("res_type", ["transmission", "reflection"])
@pytest.mark.parametrize(
    "f_L, Q_L, expected",
    [
        (1e9, 100.0, 1e7),      # 1e9 / 100 = 1e7 Hz
        (5e9, 1000.0, 5e6),     # 5e9 / 1000 = 5e6 Hz
        (10e9, 5000.0, 2e6),    # 10e9 / 5000 = 2e6 Hz
        (2e6, 250.0, 8e3),      # 2e6 / 250 = 8e3 Hz
    ],
)
def test_bw_equals_f_L_over_Q_L(res_type, f_L, Q_L, expected):
    q = make_qfactor(f_L, Q_L, res_type)
    assert q.BW == pytest.approx(expected, rel=1e-2)


@pytest.mark.parametrize(
    "f_unit, mult",
    [("Hz", 1.0), ("kHz", 1e3), ("MHz", 1e6), ("GHz", 1e9)],
)
def test_bw_is_in_hz_for_any_frequency_unit(f_unit, mult):
    q = make_qfactor(3e9, 600.0, "transmission", f_unit=f_unit, mult=mult)
    # 3e9 / 600 = 5e6 Hz, whatever unit the network uses
    assert q.BW == pytest.approx(5e6, rel=1e-2)


def test_bw_scaled_is_bw_in_frequency_unit():
    q = make_qfactor(3e9, 600.0, "transmission", f_unit="MHz", mult=1e6)
    # 5e6 Hz / 1e6 Hz per MHz = 5 MHz
    assert q.BW_scaled == pytest.approx(5.0, rel=1e-2)
    # BW [Hz] = BW_scaled [MHz] * 1e6
    assert q.BW == pytest.approx(q.BW_scaled * 1e6, rel=1e-9)


def test_bw_halves_when_Q_L_doubles():
    low_q = make_qfactor(4e9, 200.0, "transmission")
    high_q = make_qfactor(4e9, 400.0, "transmission")
    # (4e9 / 200) / (4e9 / 400) = 2e7 / 1e7 = 2
    assert low_q.BW / high_q.BW == pytest.approx(2.0, rel=1e-2)


def test_bw_is_positive_float():
    q = make_qfactor(1e9, 100.0, "reflection")
    bw = q.BW
    assert isinstance(bw, float)
    assert bw > 0  # 1e9 / 100 = 1e7 > 0


# LOOKS WRONG: BW is called the "half-power fractional bandwidth", I would expect just "half-power bandwidth", because f_L / Q_L is an absolute width in Hz (as the Returns section says) and the fractional bandwidth would be 1 / Q_L.
