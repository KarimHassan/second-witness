import numpy as np
import pytest

from skrf.frequency import Frequency
from skrf.media.cpw import CPW

# k1 = w/(w+2s) = 1/sqrt(2) when s = w*(sqrt(2)-1)/2.
# Then k1 = k1' and K(k1)/K(k1') = 1 exactly.
W = 1e-3
S_SELF = W * (np.sqrt(2) - 1) / 2
H_INF = 1.0  # 1000 times the strip width, effectively infinite


def agm(a, b):
    for _ in range(40):
        a, b = (a + b) / 2, np.sqrt(a * b)
    return a


def ratio(k):
    # K(k) = pi/(2*agm(1, k')), so K(k)/K(k') = agm(1, k)/agm(1, k')
    return agm(1.0, k) / agm(1.0, np.sqrt(1.0 - k**2))


def quasi_static(ep_r, w=W, s=S_SELF, h=H_INF, t=None, metal=False):
    cpw = CPW(frequency=Frequency(1, 10, 3, unit="GHz"),
              w=w, s=s, h=h, t=t, ep_r=ep_r, has_metal_backside=metal)
    result = cpw.analyse_quasi_static(ep_r, w, s, h, t, metal)
    return np.asarray(result[0]), np.asarray(result[1])


def expected_air(ep_r, w, s, h):
    # Ghione-Naldi, finite substrate with air backside
    k1 = w / (w + 2 * s)
    k2 = np.sinh(np.pi * w / (4 * h)) / np.sinh(np.pi * (w + 2 * s) / (4 * h))
    # ep = 1 + (ep_r-1)/2 * [K(k2)/K(k2')] / [K(k1)/K(k1')]
    ep = 1 + (ep_r - 1) / 2 * ratio(k2) / ratio(k1)
    # Z0 = 30*pi/sqrt(ep) * K(k1')/K(k1)
    z = 30 * np.pi / np.sqrt(ep) / ratio(k1)
    return z, ep


def expected_metal(ep_r, w, s, h):
    # Ghione-Naldi, conductor-backed CPW
    k1 = w / (w + 2 * s)
    k3 = np.tanh(np.pi * w / (4 * h)) / np.tanh(np.pi * (w + 2 * s) / (4 * h))
    q0, q3 = ratio(k1), ratio(k3)
    # ep = (q0 + ep_r*q3) / (q0 + q3)
    ep = (q0 + ep_r * q3) / (q0 + q3)
    # Z0 = 60*pi/sqrt(ep) / (q0 + q3)
    z = 60 * np.pi / np.sqrt(ep) / (q0 + q3)
    return z, ep


@pytest.mark.parametrize("metal", [False, True])
def test_self_complementary_geometry_thick_substrate(metal):
    z, ep = quasi_static(4.5, metal=metal)
    # ep = (4.5+1)/2 = 2.75
    assert ep == pytest.approx(2.75, rel=1e-5)
    # Z0 = 30*pi/sqrt(2.75) = 94.24778/1.658312 = 56.833
    assert z == pytest.approx(56.833, rel=1e-4)


@pytest.mark.parametrize("metal", [False, True])
def test_vacuum_substrate(metal):
    z, ep = quasi_static(1.0, metal=metal)
    # ep = 1; Z0 = 30*pi = 94.2478
    assert ep == pytest.approx(1.0, rel=1e-9)
    assert z == pytest.approx(94.2478, rel=1e-4)


@pytest.mark.parametrize("w,s,h,ep_r", [
    (1e-3, 0.5e-3, 0.5e-3, 9.8),
    (3e-3, 0.3e-3, 1.6e-3, 4.5),
    (0.2e-3, 0.4e-3, 0.3e-3, 2.2),
])
def test_air_backside_finite_height(w, s, h, ep_r):
    z, ep = quasi_static(ep_r, w=w, s=s, h=h)
    z_exp, ep_exp = expected_air(ep_r, w, s, h)  # arithmetic in helper
    assert ep == pytest.approx(ep_exp, rel=1e-4)
    assert z == pytest.approx(z_exp, rel=1e-4)


@pytest.mark.parametrize("w,s,h,ep_r", [
    (1e-3, 0.5e-3, 0.5e-3, 9.8),
    (3e-3, 0.3e-3, 1.6e-3, 4.5),
    (0.2e-3, 0.4e-3, 0.3e-3, 2.2),
])
def test_metal_backside_finite_height(w, s, h, ep_r):
    z, ep = quasi_static(ep_r, w=w, s=s, h=h, metal=True)
    z_exp, ep_exp = expected_metal(ep_r, w, s, h)  # arithmetic in helper
    assert ep == pytest.approx(ep_exp, rel=1e-4)
    assert z == pytest.approx(z_exp, rel=1e-4)


def test_complex_permittivity():
    z, ep = quasi_static(4.5 - 0.09j)
    # ep = (4.5 - 0.09j + 1)/2 = 2.75 - 0.045j
    assert ep == pytest.approx(2.75 - 0.045j, rel=1e-5)
    # Z0 = 30*pi/sqrt(2.75 - 0.045j)
    assert z == pytest.approx(30 * np.pi / np.sqrt(2.75 - 0.045j), rel=1e-4)


def test_array_permittivity():
    z, ep = quasi_static(np.array([1.0, 4.5, 9.8]))
    # (1+1)/2 = 1, (4.5+1)/2 = 2.75, (9.8+1)/2 = 5.4
    expected_ep = np.array([1.0, 2.75, 5.4])
    np.testing.assert_allclose(ep, expected_ep, rtol=1e-5)
    # Z0 = 30*pi/sqrt(ep)
    np.testing.assert_allclose(z, 30 * np.pi / np.sqrt(expected_ep), rtol=1e-4)


@pytest.mark.parametrize("metal", [False, True])
def test_dimensional_scale_invariance(metal):
    z1, ep1 = quasi_static(4.5, w=1e-3, s=0.3e-3, h=0.8e-3, metal=metal)
    z2, ep2 = quasi_static(4.5, w=7e-3, s=2.1e-3, h=5.6e-3, metal=metal)
    # all lengths times 7: ratios, and so results, are unchanged
    assert z2 == pytest.approx(z1, rel=1e-9)
    assert ep2 == pytest.approx(ep1, rel=1e-9)


@pytest.mark.parametrize("metal", [False, True])
def test_wider_gap_raises_impedance(metal):
    z_narrow, _ = quasi_static(4.5, s=0.2e-3, h=1e-3, metal=metal)
    z_wide, _ = quasi_static(4.5, s=0.6e-3, h=1e-3, metal=metal)
    assert z_wide > z_narrow


@pytest.mark.parametrize("metal", [False, True])
def test_thickness_lowers_impedance_and_permittivity(metal):
    z0, ep0 = quasi_static(4.5, s=0.3e-3, h=1e-3, metal=metal)
    zt, ept = quasi_static(4.5, s=0.3e-3, h=1e-3, t=35e-6, metal=metal)
    # metal thickness adds capacitance through air in the gaps
    assert zt < z0
    assert 1.0 < ept < ep0


@pytest.mark.parametrize("metal", [False, True])
def test_vanishing_thickness_matches_no_thickness(metal):
    z0, ep0 = quasi_static(4.5, h=1e-3, metal=metal)
    zt, ept = quasi_static(4.5, h=1e-3, t=1e-12, metal=metal)
    assert zt == pytest.approx(z0, rel=1e-6)
    assert ept == pytest.approx(ep0, rel=1e-6)


# LOOKS WRONG: `rho` is given in "ohm / m", I would expect ohm·m, because resistivity (copper 1.68e-8) has units of resistance times length.
# LOOKS WRONG: the method description says it computes the "effective width" due to thickness, but Returns lists only zl_eff and ep_reff, so I would expect the width to be listed or the sentence to say it is internal.

# NOT SETTLED: the "first-order" thickness correction has no formula here (effective width, effective gap and permittivity correction), so which exact expressions should give the values for t > 0?
