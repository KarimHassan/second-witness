import numpy as np
import pytest

from skrf.frequency import Frequency
from skrf.media.mline import MLine

EP_R = 4.5
W = 3e-3          # m
H = 1.6e-3        # m
T = 0.0           # zero thickness, so wr = w_eff = w
ZL_EFF = 50.0     # ohm, quasi-static impedance
EP_REFF = 3.4     # quasi-static effective permittivity

DISPERSIVE = [
    "hammerstadjensen",
    "kirschningjansen",
    "kobayashi",
    "schneider",
    "yamashita",
]
MODES = [None, "qucs"]


def disperse(disp, f, mode=None):
    f = np.asarray(f, dtype=float)
    line = MLine(
        frequency=Frequency(1, 10, len(f), unit="GHz"),
        w=W,
        h=H,
        t=T,
        ep_r=EP_R,
        disp=disp,
        compatibility_mode=mode,
    )
    zl = np.full(f.shape, ZL_EFF)
    ee = np.full(f.shape, EP_REFF)
    return line.analyse_dispersion(zl, ee, EP_R, W, W, H, T, f, disp)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("disp", DISPERSIVE + ["none"])
def test_returns_finite_real_positive_pair(disp, mode):
    f = np.array([1e9, 5e9, 10e9])
    result = disperse(disp, f, mode)
    assert len(result) == 2
    for value in result:
        value = np.broadcast_to(value, f.shape)
        assert np.all(np.isfinite(value))
        assert np.all(np.isreal(value))
        assert np.all(np.real(value) > 0)


@pytest.mark.parametrize("mode", MODES)
def test_none_returns_quasi_static_values(mode):
    f = np.array([1e9, 10e9, 50e9])
    z, e = disperse("none", f, mode)
    # no dispersion: z = zl_eff = 50 at every frequency
    np.testing.assert_allclose(np.broadcast_to(z, f.shape), 50.0, rtol=1e-12)
    # no dispersion: e = ep_reff = 3.4 at every frequency
    np.testing.assert_allclose(np.broadcast_to(e, f.shape), 3.4, rtol=1e-12)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("disp", DISPERSIVE)
def test_low_frequency_tends_to_quasi_static_values(disp, mode):
    # quasi-static values are the zero-frequency values; 1 Hz is effectively zero
    f = np.array([1.0, 2.0, 3.0])
    z, e = disperse(disp, f, mode)
    # z(0) = zl_eff = 50
    np.testing.assert_allclose(np.broadcast_to(z, f.shape), 50.0, rtol=1e-3)
    # e(0) = ep_reff = 3.4
    np.testing.assert_allclose(np.broadcast_to(e, f.shape), 3.4, rtol=1e-3)


@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("disp", DISPERSIVE)
def test_permittivity_depends_on_frequency(disp, mode):
    f = np.array([1e9, 10e9, 20e9])
    _, e = disperse(disp, f, mode)
    e = np.broadcast_to(e, f.shape)
    # a dispersion model gives a different e_eff at 20 GHz than at 1 GHz
    assert not np.isclose(e[0], e[-1], rtol=1e-6, atol=0)


@pytest.mark.parametrize("disp", ["kobayashi", "yamashita"])
def test_qucs_mode_keeps_quasi_static_impedance(disp):
    f = np.array([1e9, 10e9, 20e9])
    z, _ = disperse(disp, f, "qucs")
    # QUCS mode: z stays at zl_eff = 50
    np.testing.assert_allclose(np.broadcast_to(z, f.shape), 50.0, rtol=1e-12)


# LOOKS WRONG: "QUCS mode is the default", but the signature has compatibility_mode=None and 'qucs' is described as an opt-in setting; I would expect one stated default, and a named value for the ADS mode.
# LOOKS WRONG: defaults w=3 and h=1.6 are documented as metres; I would expect 3e-3 and 1.6e-3, since these look like millimetre values.
# LOOKS WRONG: rho is given in "ohm / m"; I would expect ohm·m, the unit of resistivity (1.68e-8 ohm·m for copper).
# LOOKS WRONG: Kirschning and Jansen is cited as Electronics Letters "vol. 8", Mar. 1982; I would expect vol. 18, which is the 1982 volume.

# NOT SETTLED: analyse_dispersion does not define wr and w_eff (or say how they differ when t > 0); which width, with or without thickness correction, should each receive?
