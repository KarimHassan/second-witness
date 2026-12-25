import numpy as np
import pytest

from skrf.frequency import Frequency
from skrf.media.cpw import CPW

W = 1e-3
S_SQ = W * (np.sqrt(2) - 1) / 2  # gives k1 = w/(w+2s) = 1/sqrt(2), so K(k1')/K(k1) = 1


def agm(a, b):
    for _ in range(40):
        a, b = (a + b) / 2, np.sqrt(a * b)
    return a


def ratio(k):
    """K(k)/K(k'), using K(k) = pi / (2 agm(1, k'))."""
    return agm(1.0, k) / agm(1.0, np.sqrt(1 - k**2))


def low_freq():
    # Low enough that dispersion is negligible, so the quasi-static value applies
    return Frequency(1, 2, 3, unit="kHz")


def make(**kwargs):
    params = dict(frequency=low_freq(), w=W, s=S_SQ, h=1.55, ep_r=4.5,
                  tand=0, diel="frequencyinvariant")
    params.update(kwargs)
    return CPW(**params)


def test_returns_one_value_per_frequency_point():
    z = np.asarray(make().z0_characteristic)
    assert z.shape == (3,)
    assert np.all(np.isfinite(z))


def test_air_line_self_complementary_ratio():
    z = make(ep_r=1.0).z0_characteristic
    # Z = 30*pi / sqrt(1) * K(k1')/K(k1) = 30*pi * 1 = 94.2478 ohm
    np.testing.assert_allclose(z, 30 * np.pi, rtol=1e-5)


@pytest.mark.parametrize("w, s", [(3e-3, 0.3e-3), (1e-3, 1e-3), (0.2e-3, 1e-3)])
def test_air_line_conformal_mapping(w, s):
    z = make(ep_r=1.0, w=w, s=s).z0_characteristic
    # Z = 30*pi * K(k1')/K(k1) = 30*pi / ratio(k1), with k1 = w/(w+2s)
    expected = 30 * np.pi / ratio(w / (w + 2 * s))
    np.testing.assert_allclose(z, expected, rtol=1e-5)


def test_thick_substrate_effective_permittivity():
    z = make(ep_r=4.5).z0_characteristic
    # ep_eff = (4.5 + 1)/2 = 2.75 ; Z = 30*pi/sqrt(2.75) = 56.834 ohm
    np.testing.assert_allclose(z, 30 * np.pi / np.sqrt(2.75), rtol=1e-4)


def test_finite_substrate_without_backside():
    h = 0.5e-3
    z = make(h=h, ep_r=9.8).z0_characteristic
    k1 = W / (W + 2 * S_SQ)
    k2 = np.sinh(np.pi * W / (4 * h)) / np.sinh(np.pi * (W + 2 * S_SQ) / (4 * h))
    # ep_eff = 1 + (9.8 - 1)/2 * K(k2)/K(k2') * K(k1')/K(k1)
    ep_eff = 1 + (9.8 - 1) / 2 * ratio(k2) / ratio(k1)
    # Z = 30*pi/sqrt(ep_eff) * K(k1')/K(k1)
    expected = 30 * np.pi / np.sqrt(ep_eff) / ratio(k1)
    np.testing.assert_allclose(z, expected, rtol=1e-4)


@pytest.mark.parametrize("ep_r", [1.0, 4.5])
def test_metal_backside(ep_r):
    h = 0.5e-3
    z = make(h=h, ep_r=ep_r, has_metal_backside=True).z0_characteristic
    k1 = W / (W + 2 * S_SQ)
    k3 = np.tanh(np.pi * W / (4 * h)) / np.tanh(np.pi * (W + 2 * S_SQ) / (4 * h))
    # r = K(k3)/K(k3') * K(k1')/K(k1) ; ep_eff = (1 + ep_r*r)/(1 + r)
    r = ratio(k3) / ratio(k1)
    ep_eff = (1 + ep_r * r) / (1 + r)
    # Z = 60*pi/sqrt(ep_eff) / (K(k1)/K(k1') + K(k3)/K(k3'))
    expected = 60 * np.pi / np.sqrt(ep_eff) / (ratio(k1) + ratio(k3))
    np.testing.assert_allclose(z, expected, rtol=1e-4)


def test_cross_section_scaling_invariance():
    a = make(w=1e-3, s=0.2e-3, h=0.6e-3).z0_characteristic
    b = make(w=2e-3, s=0.4e-3, h=1.2e-3).z0_characteristic
    # quasi-static impedance depends only on the ratios w:s:h
    np.testing.assert_allclose(a, b, rtol=1e-4)


def test_wider_gap_raises_impedance():
    narrow = make(s=0.1e-3).z0_characteristic
    wide = make(s=0.5e-3).z0_characteristic
    assert np.all(np.real(wide) > np.real(narrow))


def test_conductor_thickness_lowers_impedance():
    thin = make(ep_r=1.0, t=None).z0_characteristic
    thick = make(ep_r=1.0, t=35e-6).z0_characteristic
    # thickness adds capacitance between the conductors, so Z decreases
    assert np.all(np.real(thick) < np.real(thin))


def test_port_impedance_does_not_change_characteristic_impedance():
    z = make(ep_r=1.0, z0_port=50).z0_characteristic
    # still 30*pi * 1 = 94.2478 ohm
    np.testing.assert_allclose(z, 30 * np.pi, rtol=1e-5)


def test_dielectric_loss_gives_complex_impedance():
    z = make(ep_r=4.5, tand=0.1).z0_characteristic
    # ep = 4.5*(1 - 0.1j) ; ep_eff = (ep + 1)/2 = 2.75 - 0.225j
    # Z = 30*pi/sqrt(2.75 - 0.225j), imaginary part positive
    expected = 30 * np.pi / np.sqrt(2.75 - 0.225j)
    np.testing.assert_allclose(z, expected, rtol=1e-4)


def test_qucs_mode_impedance_is_real():
    z = make(tand=0.1, compatibility_mode="qucs").z0_characteristic
    np.testing.assert_allclose(np.imag(z), 0, atol=1e-12)


# LOOKS WRONG: rho is a resistivity in "ohm / m" (also "ohm /m"), I would expect ohm·m, since that is the unit of resistivity and 1.68e-8 is copper's value in ohm·m.
# LOOKS WRONG: h = 1.55 m is "equivalent to infinite height", I would expect this to hold only quasi-statically, since a substrate-mode cutoff of order c/(4 h sqrt(ep_r - 1)) is about 26 MHz and can affect dispersion.
# NOT SETTLED: whether z0_characteristic ignores z0_override; should it return the computed line impedance or the override?
