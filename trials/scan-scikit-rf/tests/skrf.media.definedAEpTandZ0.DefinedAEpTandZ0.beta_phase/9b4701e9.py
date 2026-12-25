import numpy as np
import pytest

from skrf.frequency import Frequency
from skrf.media.definedAEpTandZ0 import DefinedAEpTandZ0

# The documented RLGC model gives L = Zn*sqrt(er)/c0 and C = sqrt(er)/(c0*Zn).
# Without losses (R = G = 0): beta = omega*sqrt(L*C) = 2*pi*f*sqrt(er)/c0.
# c0 = 299792458 m/s
# 2*pi*1e9/299792458 = 20.958450 rad/m


def ghz(start, stop, npoints):
    return Frequency(start, stop, npoints, unit="GHz")


def test_beta_phase_in_vacuum():
    media = DefinedAEpTandZ0(frequency=ghz(1, 3, 3), ep_r=1.0)
    # 20.958450 * [1, 2, 3] * sqrt(1)
    expected = np.array([20.958450, 41.916900, 62.875351])
    np.testing.assert_allclose(media.beta_phase, expected, rtol=1e-6)


def test_beta_phase_with_dielectric():
    media = DefinedAEpTandZ0(frequency=ghz(1, 3, 3), ep_r=4.0)
    # 20.958450 * [1, 2, 3] * sqrt(4)
    expected = np.array([41.916900, 83.833800, 125.750701])
    np.testing.assert_allclose(media.beta_phase, expected, rtol=1e-6)


def test_beta_phase_with_frequency_dependent_ep_r_array():
    media = DefinedAEpTandZ0(
        frequency=ghz(1, 3, 3), ep_r=np.array([1.0, 4.0, 9.0])
    )
    # 20.958450 * [1*1, 2*2, 3*3]
    expected = np.array([20.958450, 83.833801, 188.626051])
    np.testing.assert_allclose(media.beta_phase, expected, rtol=1e-6)


def test_beta_phase_has_one_value_per_frequency():
    media = DefinedAEpTandZ0(frequency=ghz(1, 10, 19), ep_r=2.0)
    assert np.asarray(media.beta_phase).shape == (19,)


@pytest.mark.parametrize("z0", [25.0, 50.0, 100.0])
def test_lossless_beta_phase_does_not_depend_on_z0(z0):
    media = DefinedAEpTandZ0(frequency=ghz(1, 1, 1), ep_r=4.0, z0=z0)
    # L*C = er/c0**2, so Zn cancels: 20.958450 * sqrt(4) = 41.916900
    np.testing.assert_allclose(media.beta_phase, [41.916900], rtol=1e-6)


def test_lossless_beta_phase_does_not_depend_on_port_impedance():
    media = DefinedAEpTandZ0(
        frequency=ghz(1, 1, 1), ep_r=4.0, z0=50.0, z0_port=75.0
    )
    # 20.958450 * sqrt(4) = 41.916900
    np.testing.assert_allclose(media.beta_phase, [41.916900], rtol=1e-6)


def test_djordjevic_without_loss_has_no_dispersion():
    media = DefinedAEpTandZ0(
        frequency=ghz(1, 3, 3), ep_r=4.0, tanD=0.0,
        model="djordjevicsvensson",
    )
    # tanD = 0 gives m = 0 and eps_inf = 4
    # 20.958450 * [1, 2, 3] * sqrt(4)
    expected = np.array([41.916900, 83.833800, 125.750701])
    np.testing.assert_allclose(media.beta_phase, expected, rtol=1e-6)


def test_djordjevic_beta_phase_at_specification_frequency():
    media = DefinedAEpTandZ0(
        frequency=ghz(1, 1, 1), ep_r=4.0, tanD=0.02,
        f_low=1e3, f_high=1e12, f_ep=1e9, model="djordjevicsvensson",
    )
    # At f_ep, Re(eps) = ep_r = 4, so beta = 20.958450 * 2 = 41.916900.
    # The tolerance covers the second-order effect of tanD (about tanD**2/4).
    np.testing.assert_allclose(media.beta_phase, [41.916900], rtol=2e-4)


def test_djordjevic_beta_phase_away_from_specification_frequency():
    media = DefinedAEpTandZ0(
        frequency=ghz(10, 10, 1), ep_r=4.0, tanD=0.02,
        f_low=1e3, f_high=1e12, f_ep=1e9, model="djordjevicsvensson",
    )
    # ln((1e12+1e9j)/(1e3+1e9j)) = 6.907756 - 1.569795j
    # Passive dielectric, Im(eps) = -4*0.02 at f_ep: m = 0.08/1.569795 = 0.050962
    # eps_inf = 4 - 0.050962*6.907756 = 3.647967
    # Re(ln((1e12+1e10j)/(1e3+1e10j))) = 4.605220
    # Re(eps at 10 GHz) = 3.647967 + 0.050962*4.605220 = 3.882658
    # beta = 209.584502 * sqrt(3.882658) = 412.975
    np.testing.assert_allclose(media.beta_phase, [412.975], rtol=2e-4)


@pytest.mark.parametrize("model", ["frequencyinvariant", "djordjevicsvensson"])
def test_beta_phase_is_imaginary_part_of_gamma(model):
    media = DefinedAEpTandZ0(
        frequency=ghz(1, 10, 10), A=1.0, f_A=1e9, ep_r=3.0, tanD=0.02,
        model=model,
    )
    # gamma = alpha + j*beta
    np.testing.assert_allclose(
        media.beta_phase, np.imag(media.gamma), rtol=1e-9
    )


# LOOKS WRONG: the examples pass `tand=0.02` and `f_Ep=1e9`, but the signature has `tanD` and `f_ep`; the example names would fall into **kwargs and leave the loss at zero.
# LOOKS WRONG: eps = eps' + j*eps'*tand is stated; expected eps' - j*eps'*tand, since a passive dielectric has a negative imaginary part, as the documented Djordjevic logarithm also gives for positive m.
# LOOKS WRONG: A is given in dB/m/sqrt(Hz), but A(f) = A*sqrt(f/f_A) has a dimensionless root, so A should be in dB/m (the attenuation at f_A).

# NOT SETTLED: with nonzero A or tanD, is beta_phase just 2*pi*f*sqrt(Re(eps))/c0, or does it include the effect of complex permittivity and conductor loss, as the imaginary part of the RLGC propagation constant would?
