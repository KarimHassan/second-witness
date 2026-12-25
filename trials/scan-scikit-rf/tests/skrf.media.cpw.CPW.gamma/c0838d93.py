import numpy as np
import pytest

from skrf.frequency import Frequency
from skrf.media.cpw import CPW

C0 = 299792458.0  # speed of light in vacuum, m/s
NEGLIGIBLE_RHO = 1e-30  # ohm.m, effectively a perfect conductor


def band(start=1, stop=10, npoints=10, unit="GHz"):
    return Frequency(start, stop, npoints, unit=unit)


def k0(freq):
    # free-space phase constant: 2*pi*f/c, rad/m
    return 2 * np.pi * freq.f / C0


def ep_eff_from_gamma(media, freq):
    # beta = k0*sqrt(ep_eff)  =>  ep_eff = (beta/k0)**2
    return (media.gamma.imag / k0(freq)) ** 2


def lossy_line(freq, **kwargs):
    params = dict(w=3e-3, s=0.3e-3, h=1.55e-3, t=35e-6, ep_r=4.5,
                  diel="frequencyinvariant", rho=1.68e-8, tand=0.02)
    params.update(kwargs)
    return CPW(frequency=freq, **params)


def test_gamma_is_finite_complex_array_over_frequency():
    freq = band()
    gamma = lossy_line(freq).gamma
    assert isinstance(gamma, np.ndarray)
    assert gamma.shape == freq.f.shape
    assert np.iscomplexobj(gamma)
    assert np.all(np.isfinite(gamma))


@pytest.mark.parametrize("has_metal_backside", [False, True])
def test_passive_lossy_line_has_positive_alpha_and_beta(has_metal_backside):
    gamma = lossy_line(band(), has_metal_backside=has_metal_backside).gamma
    assert np.all(gamma.real > 0)
    assert np.all(gamma.imag > 0)


@pytest.mark.parametrize("ep_r", [2.2, 4.5, 9.8])
def test_low_frequency_beta_on_very_thick_air_backed_substrate(ep_r):
    freq = band(1, 1, 1, unit="kHz")
    media = CPW(frequency=freq, w=3e-3, s=0.3e-3, h=1.55, ep_r=ep_r,
                diel="frequencyinvariant", rho=NEGLIGIBLE_RHO, tand=0)
    # half of the field is in air and half in the substrate:
    # ep_eff = (1 + ep_r)/2 ; beta = 2*pi*1e3*sqrt(ep_eff)/299792458
    expected = 2 * np.pi * 1e3 * np.sqrt((1 + ep_r) / 2) / C0
    np.testing.assert_allclose(media.gamma.imag, expected, rtol=1e-4)


def test_default_dielectric_model_uses_ep_r_at_f_epr_tand():
    freq = band(10, 10, 1, unit="kHz")
    media = CPW(frequency=freq, ep_r=4.5, tand=0, f_epr_tand=1e4,
                rho=NEGLIGIBLE_RHO)
    # ep_eff = (1 + 4.5)/2 = 2.75 ; beta = 2*pi*1e4*sqrt(2.75)/299792458
    expected = 2 * np.pi * 1e4 * np.sqrt(2.75) / C0
    np.testing.assert_allclose(media.gamma.imag, expected, rtol=1e-4)


@pytest.mark.parametrize("has_metal_backside", [False, True])
def test_air_substrate_propagates_at_speed_of_light(has_metal_backside):
    freq = band()
    media = lossy_line(freq, ep_r=1.0, tand=0, rho=NEGLIGIBLE_RHO,
                       has_metal_backside=has_metal_backside)
    # ep_eff = 1 everywhere, so beta = 2*pi*f/c
    np.testing.assert_allclose(media.gamma.imag, k0(freq), rtol=1e-6)


@pytest.mark.parametrize("has_metal_backside", [False, True])
def test_effective_permittivity_bounded_and_non_decreasing(has_metal_backside):
    freq = band(1, 100, 100)
    media = lossy_line(freq, tand=0, rho=NEGLIGIBLE_RHO,
                       has_metal_backside=has_metal_backside)
    ep_eff = ep_eff_from_gamma(media, freq)
    # the field is shared between air (1) and substrate (4.5)
    assert np.all(ep_eff > 1.0)
    assert np.all(ep_eff <= 4.5 + 1e-9)
    # dispersion moves the field into the substrate as frequency rises
    assert np.all(np.diff(ep_eff) >= -1e-9)


def test_metal_backside_increases_low_frequency_beta():
    freq = band(1, 1, 1, unit="MHz")
    air = lossy_line(freq, tand=0, has_metal_backside=False)
    metal = lossy_line(freq, tand=0, has_metal_backside=True)
    # the lower ground plane pulls more field into the substrate
    assert np.all(metal.gamma.imag > air.gamma.imag)


def test_lossless_line_has_no_attenuation():
    gamma = lossy_line(band(), tand=0, rho=NEGLIGIBLE_RHO).gamma
    # no dielectric loss, negligible conductor loss: alpha = 0
    np.testing.assert_allclose(gamma.real, 0, atol=1e-8)


def test_dielectric_loss_increases_with_tand():
    freq = band()
    low = lossy_line(freq, tand=0.001, rho=NEGLIGIBLE_RHO).gamma.real
    high = lossy_line(freq, tand=0.02, rho=NEGLIGIBLE_RHO).gamma.real
    assert np.all(low > 0)
    assert np.all(high > low)


def test_conductor_loss_scales_with_square_root_of_resistivity():
    freq = band()
    a1 = lossy_line(freq, tand=0, rho=1.68e-8).gamma.real
    a4 = lossy_line(freq, tand=0, rho=4 * 1.68e-8).gamma.real
    # Wheeler: alpha_c is proportional to Rs = sqrt(pi*f*mu*rho)
    # so alpha(4*rho)/alpha(rho) = sqrt(4) = 2
    assert np.all(a1 > 0)
    np.testing.assert_allclose(a4, 2 * a1, rtol=1e-6)


def test_conductor_and_dielectric_losses_add():
    freq = band()
    total = lossy_line(freq).gamma.real
    conductor = lossy_line(freq, tand=0).gamma.real
    dielectric = lossy_line(freq, rho=NEGLIGIBLE_RHO).gamma.real
    # alpha = alpha_c + alpha_d
    np.testing.assert_allclose(total, conductor + dielectric, rtol=1e-2)


def test_gamma_does_not_depend_on_port_or_override_impedance():
    freq = band()
    reference = lossy_line(freq).gamma
    changed = lossy_line(freq, z0_port=75, z0_override=30).gamma
    # impedance settings do not change the propagation constant
    np.testing.assert_allclose(changed, reference, rtol=1e-12)

# LOOKS WRONG: `rho` is given in "ohm / m", I would expect ohm·m, because resistivity (1.68e-8 for copper) is resistance times length.
# LOOKS WRONG: the class says a compatibility mode mimics QUCS or Keysight ADS, I would expect an 'ads' option or no mention of ADS, because `compatibility_mode` documents only 'qucs'.
# NOT SETTLED: `gamma` and the class text give no formulas for conductor or dielectric attenuation; which exact expressions should alpha follow?
# NOT SETTLED: `t=None` is documented only as no width correction; should conductor loss then be zero, or computed some other way despite `rho` being set?
