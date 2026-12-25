import numpy as np
import pytest

from skrf.frequency import Frequency
from skrf.media.rectangularWaveguide import RectangularWaveguide


def band():
    # 8, 9, 10, 11, 12 GHz, so index 2 is exactly 10 GHz
    return Frequency(8, 12, 5, unit="GHz")


F0 = 10e9  # Hz
I0 = 2     # (10 - 8) GHz / 1 GHz step = index 2


def test_returns_rectangular_waveguide_on_given_frequency():
    freq = band()
    wg = RectangularWaveguide.from_z0(freq, z0=500, f=F0)
    assert isinstance(wg, RectangularWaveguide)
    # 5 points from 8 to 12 GHz: 8e9, 9e9, 10e9, 11e9, 12e9
    np.testing.assert_allclose(wg.frequency.f, [8e9, 9e9, 10e9, 11e9, 12e9])


def test_uses_te10_mode():
    wg = RectangularWaveguide.from_z0(band(), z0=500, f=F0)
    assert wg.mode_type == "te"
    assert wg.m == 1
    assert wg.n == 0


@pytest.mark.parametrize("z0", [400, 500, 800, 2000])
def test_target_impedance_reached_with_perfect_walls(z0):
    wg = RectangularWaveguide.from_z0(band(), z0=z0, f=F0, rho=None)
    # expected: the requested z0 itself, at 10 GHz
    np.testing.assert_allclose(wg.z0_characteristic[I0], z0, rtol=1e-6)


def test_target_impedance_reached_with_default_walls():
    wg = RectangularWaveguide.from_z0(band(), z0=500, f=F0)
    # expected: 500 ohm; 1 % allowance for the effect of copper wall loss
    np.testing.assert_allclose(wg.z0_characteristic[I0], 500, rtol=1e-2)


@pytest.mark.parametrize(
    "ep_r, mu_r, z0",
    [
        (2.2, 1, 350),  # z0 above 376.73 / sqrt(2.2) = 254 ohm
        (1, 2, 700),    # z0 above 376.73 * sqrt(2) = 532.8 ohm
        (4, 1, 250),    # z0 above 376.73 / 2 = 188.4 ohm
    ],
)
def test_target_impedance_reached_in_filled_guide(ep_r, mu_r, z0):
    wg = RectangularWaveguide.from_z0(
        band(), z0=z0, f=F0, ep_r=ep_r, mu_r=mu_r, rho=None
    )
    # expected: the requested z0 itself, at 10 GHz
    np.testing.assert_allclose(wg.z0_characteristic[I0], z0, rtol=1e-6)


def test_design_frequency_outside_band():
    f = 20e9
    wg = RectangularWaveguide.from_z0(band(), z0=500, f=f, rho=None)
    # rebuild the same cross section at the design frequency only
    at_f = RectangularWaveguide(
        Frequency(20, 20, 1, unit="GHz"), a=wg.a, b=wg.b, rho=None
    )
    # expected: the requested 500 ohm at 20 GHz
    np.testing.assert_allclose(at_f.z0_characteristic[0], 500, rtol=1e-6)


def test_mode_propagates_at_design_frequency():
    wg = RectangularWaveguide.from_z0(band(), z0=500, f=F0, rho=None)
    # a real 500 ohm at 10 GHz requires a cutoff below 10e9 Hz
    assert np.all(np.real(wg.f_cutoff) < F0)
    assert np.all(np.real(wg.a) > 0)


def test_width_scales_inversely_with_design_frequency():
    low = RectangularWaveguide.from_z0(band(), z0=500, f=10e9, rho=None)
    high = RectangularWaveguide.from_z0(band(), z0=500, f=20e9, rho=None)
    # same z0 means same fc/f, and fc ~ 1/a, so a(20 GHz) = a(10 GHz) * 10/20
    np.testing.assert_allclose(high.a, low.a * 0.5, rtol=1e-6)


def test_width_scales_with_refractive_index():
    air = RectangularWaveguide.from_z0(band(), z0=500, f=F0, rho=None)
    filled = RectangularWaveguide.from_z0(
        band(), z0=500, f=F0, ep_r=2, mu_r=2, rho=None
    )
    # intrinsic impedance sqrt(2/2) = 1x, index sqrt(2*2) = 2x, so a halves
    np.testing.assert_allclose(filled.a, air.a / 2, rtol=1e-6)


@pytest.mark.parametrize(
    "ep_r, mu_r, z0",
    [
        (4, 1, 250),   # intrinsic impedance x 1/2, so z0 = 500/2; index 2
        (1, 4, 1000),  # intrinsic impedance x 2, so z0 = 500*2; index 2
    ],
)
def test_width_for_equal_normalized_impedance(ep_r, mu_r, z0):
    air = RectangularWaveguide.from_z0(band(), z0=500, f=F0, rho=None)
    filled = RectangularWaveguide.from_z0(
        band(), z0=z0, f=F0, ep_r=ep_r, mu_r=mu_r, rho=None
    )
    # same z0/eta means same fc/f; index sqrt(4*1) = 2, so a halves
    np.testing.assert_allclose(filled.a, air.a / 2, rtol=1e-6)


def test_extra_keyword_z0_port_is_forwarded():
    wg = RectangularWaveguide.from_z0(band(), z0=500, f=F0, z0_port=50, rho=None)
    ntwk = wg.line(10, "mm")
    # networks are renormalized to the 50 ohm port impedance
    np.testing.assert_allclose(ntwk.z0, 50)
    # the media's own characteristic impedance stays at the requested 500 ohm
    np.testing.assert_allclose(wg.z0_characteristic[I0], 500, rtol=1e-6)


# NOT SETTLED: "characteristic impedance" has no formula, and waveguides admit wave, power-voltage and power-current definitions, so the expected width is not tested; which definition and formula does from_z0 invert, and does it include wall loss?
# NOT SETTLED: z0 may be an array while f is a single number; should an array z0 give one width per element, and how do its elements relate to the frequency points?
