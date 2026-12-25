import numpy as np
import pytest

from skrf.frequency import Frequency
from skrf.media.circularWaveguide import CircularWaveguide

# Speed of light in vacuum (m/s), exact SI value
C0 = 299792458.0
# First zero of J1'(x), which sets the TE11 cut-off: kc = 1.8411837813 / r
P11 = 1.841183781340659

# (ep_r, mu_r, z0). Each z0 is above the filling's intrinsic impedance
# 376.73 * sqrt(mu_r / ep_r), so a propagating TE mode can reach it.
CASES = [
    (1.0, 1.0, 500.0),  # intrinsic: 376.73 ohm
    (1.0, 1.0, 1000.0),  # intrinsic: 376.73 ohm
    (2.2, 1.0, 350.0),  # intrinsic: 376.73 / sqrt(2.2) = 254.0 ohm
    (1.0, 2.0, 700.0),  # intrinsic: 376.73 * sqrt(2) = 532.8 ohm
    (4.0, 1.5, 300.0),  # intrinsic: 376.73 * sqrt(1.5 / 4) = 230.7 ohm
]


def make_frequency():
    # 3 points: 90, 100, 110 GHz, so index 1 is 100 GHz
    return Frequency(90, 110, 3, unit="ghz")


F_DESIGN = 100e9  # Hz


def test_returns_circular_waveguide():
    wg = CircularWaveguide.from_z0(make_frequency(), z0=500.0, f=F_DESIGN)
    assert isinstance(wg, CircularWaveguide)


def test_uses_te11_mode():
    wg = CircularWaveguide.from_z0(make_frequency(), z0=500.0, f=F_DESIGN)
    # "assuming the fundamental TE11 mode"
    assert wg.mode_type == "te"
    assert wg.m == 1
    assert wg.n == 1


def test_cutoff_wave_number_is_te11_for_returned_radius():
    wg = CircularWaveguide.from_z0(make_frequency(), z0=500.0, f=F_DESIGN)
    # TE11: kc = p'11 / r = 1.841183781340659 / r
    np.testing.assert_allclose(wg.kc, P11 / wg.r, rtol=1e-6)


@pytest.mark.parametrize("ep_r, mu_r, z0", CASES)
def test_impedance_at_design_frequency_equals_requested(ep_r, mu_r, z0):
    wg = CircularWaveguide.from_z0(
        make_frequency(), z0=z0, f=F_DESIGN, ep_r=ep_r, mu_r=mu_r
    )
    # expected value is the requested z0 itself, at index 1 (100 GHz)
    np.testing.assert_allclose(wg.z0_characteristic[1], z0, rtol=1e-6)


@pytest.mark.parametrize("ep_r, mu_r, z0", CASES)
def test_design_frequency_is_above_cutoff(ep_r, mu_r, z0):
    wg = CircularWaveguide.from_z0(
        make_frequency(), z0=z0, f=F_DESIGN, ep_r=ep_r, mu_r=mu_r
    )
    assert np.isreal(wg.r)
    assert np.real(wg.r) > 0
    # a finite real impedance in a lossless guide needs propagation:
    # r > p'11 * c0 / (2 * pi * f * sqrt(ep_r * mu_r))
    r_min = P11 * C0 / (2 * np.pi * F_DESIGN * np.sqrt(ep_r * mu_r))
    assert np.real(wg.r) > r_min


def test_design_frequency_need_not_be_band_centre():
    freq = make_frequency()
    wg = CircularWaveguide.from_z0(freq, z0=600.0, f=90e9)
    # 90 GHz is index 0; expected value is the requested 600 ohm
    np.testing.assert_allclose(wg.z0_characteristic[0], 600.0, rtol=1e-6)


def test_design_frequency_outside_band():
    wg = CircularWaveguide.from_z0(make_frequency(), z0=500.0, f=200e9)
    at_design = Frequency(200, 200, 1, unit="ghz")
    same_guide = CircularWaveguide(at_design, r=wg.r, mode_type="te", m=1, n=1)
    # evaluated at 200 GHz, the same radius must give the requested 500 ohm
    np.testing.assert_allclose(same_guide.z0_characteristic, 500.0, rtol=1e-6)


def test_radius_independent_of_frequency_band():
    wg_a = CircularWaveguide.from_z0(make_frequency(), z0=500.0, f=F_DESIGN)
    wg_b = CircularWaveguide.from_z0(
        Frequency(75, 130, 12, unit="ghz"), z0=500.0, f=F_DESIGN
    )
    # the geometry is fixed by z0 and f only
    np.testing.assert_allclose(wg_a.r, wg_b.r, rtol=1e-12)


def test_radius_scales_inversely_with_design_frequency():
    wg_1 = CircularWaveguide.from_z0(make_frequency(), z0=500.0, f=100e9)
    wg_2 = CircularWaveguide.from_z0(make_frequency(), z0=500.0, f=200e9)
    # lossless guide: impedance depends on f * r, so r(200 GHz) = r(100 GHz) / 2
    np.testing.assert_allclose(wg_2.r, wg_1.r / 2, rtol=1e-6)


@pytest.mark.parametrize("ep_r, mu_r", [(2.2, 1.0), (1.0, 2.0), (4.0, 1.5)])
def test_radius_scales_with_filling(ep_r, mu_r):
    vac = CircularWaveguide.from_z0(make_frequency(), z0=500.0, f=F_DESIGN)
    # Maxwell scaling: impedance scales by sqrt(mu_r / ep_r),
    # electrical size by sqrt(ep_r * mu_r)
    z0_filled = 500.0 * np.sqrt(mu_r / ep_r)
    filled = CircularWaveguide.from_z0(
        make_frequency(), z0=z0_filled, f=F_DESIGN, ep_r=ep_r, mu_r=mu_r
    )
    # r_filled = r_vacuum / sqrt(ep_r * mu_r)
    np.testing.assert_allclose(filled.r, vac.r / np.sqrt(ep_r * mu_r), rtol=1e-6)


def test_z0_port_is_forwarded_without_changing_geometry():
    plain = CircularWaveguide.from_z0(make_frequency(), z0=500.0, f=F_DESIGN)
    ported = CircularWaveguide.from_z0(
        make_frequency(), z0=500.0, f=F_DESIGN, z0_port=50.0
    )
    np.testing.assert_allclose(ported.z0_port, 50.0)
    np.testing.assert_allclose(ported.r, plain.r, rtol=1e-12)
    # the port impedance does not alter the characteristic impedance (500 ohm)
    np.testing.assert_allclose(ported.z0_characteristic[1], 500.0, rtol=1e-6)


# LOOKS WRONG: the class table lists transverse wave numbers kx (a) and ky (b), I would expect only the radial cut-off wave number kc, because a circular guide has no a and b sides.
# LOOKS WRONG: the `rho` property says "conductivity of sidewalls in ohm*m", I would expect "resistivity", because ohm*m is the unit of resistivity and the constructor calls it resistivity.

# NOT SETTLED: no formula is given for the characteristic impedance, so the absolute radius is not tested; is it the TE wave impedance omega*mu/beta, or a power-voltage or power-current impedance?
# NOT SETTLED: when `rho` is passed to from_z0, should the requested z0 be matched with wall loss included, or for the lossless guide?
