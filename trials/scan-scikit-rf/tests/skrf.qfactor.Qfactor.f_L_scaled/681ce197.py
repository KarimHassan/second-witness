import numpy as np
import pytest

from skrf.network import Network
from skrf.qfactor import Qfactor

# Hz per unit, from the SI prefixes
HZ_PER_UNIT = {"Hz": 1.0, "kHz": 1e3, "MHz": 1e6, "GHz": 1e9}

F_L_HZ = 3.0e9  # true loaded resonant frequency of the synthetic resonator
Q_L = 1000.0    # true loaded Q-factor


def make_qfactor(unit, res_type, f_l_hz=F_L_HZ):
    # Sweep spans f_L +/- 3 bandwidths (bandwidth = f_L / Q_L)
    f_hz = np.linspace(f_l_hz * (1 - 3 / Q_L), f_l_hz * (1 + 3 / Q_L), 201)
    t = 2 * (f_hz - f_l_hz) / f_l_hz
    lorentz = 1 / (1 + 1j * Q_L * t)
    if res_type == "transmission":
        s = 0.2 * lorentz        # maximum at f_L
    else:
        s = 1 - 0.5 * lorentz    # minimum at f_L
    rng = np.random.default_rng(1)
    s = s + 1e-6 * (rng.standard_normal(f_hz.size) + 1j * rng.standard_normal(f_hz.size))
    ntwk = Network(f=f_hz / HZ_PER_UNIT[unit], f_unit=unit, s=s.reshape(-1, 1, 1))
    # Guard: the network must hold the intended frequencies in Hz
    np.testing.assert_allclose(ntwk.f, f_hz, rtol=1e-12)
    return Qfactor(ntwk, res_type=res_type)


@pytest.mark.parametrize("res_type", ["transmission", "reflection"])
@pytest.mark.parametrize(
    "unit, expected",
    [
        ("Hz", 3.0e9),   # 3e9 Hz / 1
        ("kHz", 3.0e6),  # 3e9 Hz / 1e3
        ("MHz", 3.0e3),  # 3e9 Hz / 1e6
        ("GHz", 3.0),    # 3e9 Hz / 1e9
    ],
)
def test_f_L_scaled_is_resonant_frequency_in_network_unit(unit, expected, res_type):
    q = make_qfactor(unit, res_type)
    q.fit()
    # rel=1e-4 is a tenth of the bandwidth f_L / Q_L
    assert q.f_L_scaled == pytest.approx(expected, rel=1e-4)


@pytest.mark.parametrize("unit", ["Hz", "kHz", "MHz", "GHz"])
def test_f_L_scaled_matches_f_L_divided_by_unit(unit):
    q = make_qfactor(unit, "transmission")
    q.fit()
    # f_L is in Hz, so the scaled value is f_L / (Hz per unit)
    assert q.f_L_scaled == pytest.approx(q.f_L / HZ_PER_UNIT[unit], rel=1e-12)


def test_f_L_scaled_returns_float():
    q = make_qfactor("GHz", "transmission")
    q.fit()
    assert isinstance(q.f_L_scaled, float)


def test_f_L_scaled_follows_the_data():
    q = make_qfactor("MHz", "transmission", f_l_hz=1.25e9)
    q.fit()
    # 1.25e9 Hz / 1e6 = 1250 MHz
    assert q.f_L_scaled == pytest.approx(1250.0, rel=1e-4)


# NOT SETTLED: f_L_scaled before fit() has been called is not described; should it return the scaled initial estimate f_L0, or is it only available after a fit?
