import numpy as np
import pytest

from skrf.frequency import Frequency
from skrf.media.circularWaveguide import CircularWaveguide

# The documentation gives no formula for the characteristic impedance, so these tests
# check only its stated type and properties that do not depend on the impedance definition.

R = 0.01  # radius in metres

# Cutoff frequencies for r = 0.01 m, air filled: fc = c * u / (2*pi*r)
#   TE11: u = 1.8412 -> 8.79 GHz
#   TM01: u = 2.4048 -> 11.47 GHz
#   TE21: u = 3.0542 -> 14.57 GHz
#   TE01: u = 3.8317 -> 18.28 GHz
#   TM11: u = 3.8317 -> 18.28 GHz
MODES = [("te", 1, 1), ("tm", 0, 1), ("te", 2, 1), ("te", 0, 1), ("tm", 1, 1)]


def make_freq(start=25.0, stop=40.0, npoints=7):
    return Frequency(start, stop, npoints, unit="GHz")


def z_of(freq, mode=("te", 1, 1), **kwargs):
    mode_type, m, n = mode
    kwargs.setdefault("r", R)
    wg = CircularWaveguide(freq, mode_type=mode_type, m=m, n=n, **kwargs)
    return wg.z0_characteristic


@pytest.mark.parametrize("mode", MODES)
def test_returns_one_finite_value_per_frequency(mode):
    z = z_of(make_freq(npoints=7), mode)
    assert isinstance(z, np.ndarray)
    assert z.shape == (7,)  # npoints = 7
    assert np.all(np.isfinite(z))


@pytest.mark.parametrize("mode", MODES)
def test_lossless_above_cutoff_is_real_and_positive(mode):
    # 25 GHz exceeds every cutoff listed above; a propagating lossless mode
    # carries real power, so its impedance is resistive.
    z = z_of(make_freq(25, 40), mode)
    assert np.all(z.real > 0)
    np.testing.assert_allclose(z.imag, 0, atol=1e-8 * np.max(np.abs(z)))


@pytest.mark.parametrize("mode", MODES)
def test_lossless_below_cutoff_is_purely_reactive(mode):
    # 2 to 5 GHz is below every cutoff listed above; an evanescent mode
    # carries no real power.
    z = z_of(make_freq(2, 5), mode)
    assert np.all(np.abs(z.imag) > 0)
    np.testing.assert_allclose(z.real, 0, atol=1e-8 * np.max(np.abs(z)))


@pytest.mark.parametrize("mode", MODES)
def test_geometric_scaling_leaves_impedance_unchanged(mode):
    # Maxwell scaling: halving r and doubling f keeps f/fc the same.
    z_large = z_of(make_freq(25, 40), mode, r=R)
    z_small = z_of(make_freq(50, 80), mode, r=R / 2)  # 25*2 = 50, 40*2 = 80
    np.testing.assert_allclose(z_small, z_large, rtol=1e-9)


@pytest.mark.parametrize("mode", MODES)
def test_equal_material_scaling_with_inverse_frequency_scaling(mode):
    # ep_r and mu_r both times 2: sqrt(mu/ep) is unchanged, and halving f
    # leaves the wave number 2*pi*f*sqrt(mu*ep) unchanged.
    z_ref = z_of(make_freq(30, 40), mode, ep_r=1, mu_r=1)
    z_filled = z_of(make_freq(15, 20), mode, ep_r=2, mu_r=2)  # 30/2 = 15, 40/2 = 20
    np.testing.assert_allclose(z_filled, z_ref, rtol=1e-9)


@pytest.mark.parametrize("mode", MODES)
def test_constant_array_materials_match_scalars(mode):
    freq = make_freq(npoints=5)
    z_scalar = z_of(freq, mode, ep_r=2.1, mu_r=1.2)
    z_array = z_of(freq, mode, ep_r=np.full(5, 2.1), mu_r=np.full(5, 1.2))
    np.testing.assert_allclose(z_array, z_scalar, rtol=1e-12)


@pytest.mark.parametrize("mode", MODES)
def test_each_frequency_is_evaluated_independently(mode):
    z_band = z_of(Frequency(25, 40, 4, unit="GHz"), mode)  # 25, 30, 35, 40 GHz
    z_single = z_of(Frequency(30, 30, 1, unit="GHz"), mode)
    np.testing.assert_allclose(z_single[0], z_band[1], rtol=1e-12)


@pytest.mark.parametrize("mode", MODES)
def test_port_impedance_does_not_change_characteristic_impedance(mode):
    # z0_port only renormalizes generated networks away from the media's z0.
    freq = make_freq()
    np.testing.assert_allclose(
        z_of(freq, mode, z0_port=50), z_of(freq, mode), rtol=1e-12
    )


@pytest.mark.parametrize("mode", MODES)
def test_finite_resistivity_gives_finite_passive_impedance(mode):
    z = z_of(make_freq(npoints=6), mode, rho=1.7e-8)
    assert z.shape == (6,)  # npoints = 6
    assert np.all(np.isfinite(z))
    assert np.all(z.real > 0)


# LOOKS WRONG: the `rho` property says "conductivity of sidewalls in ohm*m", I would expect "resistivity", because ohm*m is the unit of resistivity and the constructor calls it that.
# LOOKS WRONG: the class table lists transverse wave numbers `kx` and `ky`, I would expect only the radial cut-off wave number `kc`, because kx and ky belong to rectangular geometry.
# LOOKS WRONG: the class table gives `gamma` as the variable for k_z, I would expect gamma = j*k_z, because a propagation constant and a longitudinal wave number differ by a factor of j.
# NOT SETTLED: no formula or definition is given for the characteristic impedance; is it the TE/TM wave impedance, or a power-voltage, power-current or voltage-current impedance?
# NOT SETTLED: when `z0_override` is set, should `z0_characteristic` still return the waveguide's own impedance or the override value?
