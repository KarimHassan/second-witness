import numpy as np
import pytest

from skrf.network import Network
from skrf.qfactor import Qfactor

F_L = 1e9  # resonant frequency of the synthetic data [Hz]
Q_L = 100.0  # loaded Q of the synthetic data
UNITS = {"Hz": 1.0, "kHz": 1e3, "MHz": 1e6, "GHz": 1e9}  # Hz per unit


def make_fitted(res_type, unit, f_l=F_L, q_l=Q_L):
    # Frequency span is f_L +/- 3 * f_L / Q_L
    f_hz = np.linspace(f_l * (1 - 3 / q_l), f_l * (1 + 3 / q_l), 401)
    lorentz = 1 / (1 + 1j * q_l * 2 * (f_hz - f_l) / f_l)
    if res_type == "transmission":
        s = 0.5 * lorentz  # peak at f_l
    else:
        s = 1 - 0.5 * lorentz  # dip at f_l
    ntwk = Network(f=f_hz / UNITS[unit], s=s.reshape(-1, 1, 1), z0=50, f_unit=unit)
    np.testing.assert_allclose(ntwk.f, f_hz, rtol=1e-12)  # .f is in Hz
    q = Qfactor(ntwk, res_type=res_type)
    q.fit()
    return q


@pytest.mark.parametrize("res_type", ["transmission", "reflection"])
@pytest.mark.parametrize("unit", list(UNITS))
def test_bw_scaled_is_bw_in_frequency_unit(res_type, unit):
    q = make_fitted(res_type, unit)
    # BW is in Hz, so BW_scaled = BW / (Hz per unit)
    assert q.BW_scaled == pytest.approx(q.BW / UNITS[unit], rel=1e-12)


@pytest.mark.parametrize("unit", list(UNITS))
def test_bw_scaled_matches_half_power_width_of_transmission_data(unit):
    q = make_fitted("transmission", unit)
    # |S|^2 halves where 2 * Q_L * df / f_L = +/-1, so full width = f_L / Q_L
    # = 1e9 / 100 = 1e7 Hz: 1e7 Hz, 1e4 kHz, 10 MHz, 0.01 GHz
    expected = 1e7 / UNITS[unit]
    # rel=5e-3 covers exact -3 dB versus half power (about 0.24 % apart)
    assert q.BW_scaled == pytest.approx(expected, rel=5e-3)


@pytest.mark.parametrize("res_type", ["transmission", "reflection"])
def test_bw_scaled_is_independent_of_unit_choice_in_hz(res_type):
    q_mhz = make_fitted(res_type, "MHz")
    q_ghz = make_fitted(res_type, "GHz")
    # 1 GHz = 1000 MHz, so the value in MHz is 1000 times the value in GHz
    assert q_mhz.BW_scaled == pytest.approx(1000 * q_ghz.BW_scaled, rel=1e-5)


def test_bw_scaled_for_another_resonance():
    q = make_fitted("transmission", "GHz", f_l=5e9, q_l=250.0)
    # f_L / Q_L = 5e9 / 250 = 2e7 Hz = 0.02 GHz
    assert q.BW_scaled == pytest.approx(0.02, rel=5e-3)


def test_bw_scaled_is_positive_real_scalar():
    q = make_fitted("transmission", "MHz")
    value = q.BW_scaled
    assert np.ndim(value) == 0
    assert np.isrealobj(value)
    assert value > 0


# LOOKS WRONG: `verbose` is documented as "Default is False", but the signature has `verbose: bool | None=None`; I would expect the two to agree.

# NOT SETTLED: BW has no stated formula or 3-dB reference level, so is it fitted f_L/Q_L for every `res_type`, including reflection and absorption dips?
