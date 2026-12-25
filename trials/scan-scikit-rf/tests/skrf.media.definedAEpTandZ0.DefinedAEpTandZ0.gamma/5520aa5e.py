import numpy as np
import pytest

from skrf.frequency import Frequency
from skrf.media.definedAEpTandZ0 import DefinedAEpTandZ0

C0 = 299792458.0  # speed of light in vacuum, m/s
NP_PER_DB = np.log(10) / 20  # 0.11512925464970229 Np per dB


def make_freq():
    # 1, 2, 3, 4 GHz
    return Frequency(1, 4, 4, unit="GHz")


def make(**kwargs):
    return DefinedAEpTandZ0(frequency=make_freq(), **kwargs)


def test_gamma_has_one_value_per_frequency():
    gamma = make(A=1.0, f_A=1e9, ep_r=3.0, tanD=0.02).gamma
    assert np.shape(gamma) == (4,)
    assert np.all(np.isfinite(gamma))


def test_default_medium_is_lossless_vacuum_line():
    # ep_r=1, A=0, tanD=0: L*C = 1/C0^2, so gamma = j*2*pi*f/C0
    # at 1 GHz: 2*pi*1e9/299792458 = 20.958450 rad/m, then x2, x3, x4
    expected = 1j * 20.958450 * np.array([1, 2, 3, 4])
    np.testing.assert_allclose(make().gamma, expected, rtol=1e-6, atol=1e-12)


@pytest.mark.parametrize("model", ["frequencyinvariant", "djordjevicsvensson"])
def test_lossless_dielectric_phase_constant(model):
    # gamma = j*w*sqrt(L*C) = j*2*pi*f*sqrt(4)/C0
    # at 1 GHz: 2*pi*1e9*2/299792458 = 41.916900 rad/m, then x2, x3, x4
    # tanD=0 means no dispersion in either model
    expected = 1j * 41.916900 * np.array([1, 2, 3, 4])
    gamma = make(ep_r=4.0, tanD=0.0, model=model).gamma
    np.testing.assert_allclose(gamma, expected, rtol=1e-6, atol=1e-9)


def test_conductor_loss_at_reference_frequency_and_sqrt_scaling():
    # A(f) = 1*sqrt(f/1 GHz) dB/m; Np/m = dB/m * ln(10)/20
    # 1 GHz: 1 * 0.11512925 = 0.11512925
    # 2 GHz: 1.41421356 * 0.11512925 = 0.16281736
    # 3 GHz: 1.73205081 * 0.11512925 = 0.19940972
    # 4 GHz: 2 * 0.11512925 = 0.23025851
    expected = np.array([0.11512925, 0.16281736, 0.19940972, 0.23025851])
    gamma = make(A=1.0, f_A=1e9, ep_r=3.0, tanD=0.0).gamma
    np.testing.assert_allclose(gamma.real, expected, rtol=1e-6)


def test_conductor_loss_with_default_reference_frequency():
    # f_A = 1 Hz: A(1 GHz) = 1e-4*sqrt(1e9) = 3.1622777 dB/m
    # 3.1622777 * 0.11512925 = 0.3640707 Np/m; scales with sqrt(f/1 GHz)
    expected = 0.3640707 * np.sqrt([1, 2, 3, 4])
    gamma = make(A=1e-4, ep_r=2.0).gamma
    np.testing.assert_allclose(gamma.real, expected, rtol=1e-6)


def test_conductor_loss_adds_to_dielectric_loss():
    # difference in real part = A(f) = 2*sqrt(f/1 GHz) dB/m, converted to Np/m
    with_a = make(A=2.0, f_A=1e9, ep_r=3.0, tanD=0.02).gamma
    without_a = make(A=0.0, f_A=1e9, ep_r=3.0, tanD=0.02).gamma
    expected = 2.0 * np.sqrt([1, 2, 3, 4]) * NP_PER_DB
    np.testing.assert_allclose(with_a.real - without_a.real, expected, rtol=1e-8)


def test_dielectric_loss_is_positive_and_grows_with_tand():
    # passive medium: attenuation is > 0 and larger for a larger loss tangent
    low = make(ep_r=3.0, tanD=0.01).gamma
    high = make(ep_r=3.0, tanD=0.02).gamma
    assert np.all(low.real > 0)
    assert np.all(high.real > low.real)


def test_gamma_is_composed_of_the_referenced_parts():
    # See Also: alpha = alpha_conductor + alpha_dielectric, beta = beta_phase
    media = make(A=1.0, f_A=1e9, ep_r=3.0, tanD=0.02)
    ones = np.ones(4)
    alpha = (media.alpha_conductor + media.alpha_dielectric) * ones
    beta = media.beta_phase * ones
    np.testing.assert_allclose(media.gamma.real, alpha, rtol=1e-10)
    np.testing.assert_allclose(media.gamma.imag, beta, rtol=1e-10)


def test_models_agree_at_specification_frequency():
    # ep_r and tanD are specified at f_ep = 1 GHz (first frequency point)
    kwargs = dict(A=1.0, f_A=1e9, ep_r=4.0, tanD=0.02, f_ep=1e9)
    invariant = make(model="frequencyinvariant", **kwargs).gamma
    dispersive = make(model="djordjevicsvensson", **kwargs).gamma
    np.testing.assert_allclose(dispersive[0], invariant[0], rtol=1e-8)


def test_djordjevic_permittivity_decreases_with_frequency():
    # causal wideband Debye model: ep_r' falls as f rises between f_low and
    # f_high, so beta/f (proportional to sqrt(ep_r')) must fall too
    media = make(ep_r=4.0, tanD=0.02, model="djordjevicsvensson")
    beta_over_f = media.gamma.imag / np.array([1e9, 2e9, 3e9, 4e9])
    assert np.all(np.diff(beta_over_f) < 0)


@pytest.mark.parametrize("other", [dict(z0=75.0), dict(z0_port=75.0)])
def test_gamma_does_not_depend_on_impedances(other):
    # attenuation and ep_r fix the propagation constant; z0 only scales
    # R, L, G, C reciprocally and z0_port only renormalizes networks
    kwargs = dict(A=1.0, f_A=1e9, ep_r=3.0, tanD=0.02)
    np.testing.assert_allclose(
        make(**other, **kwargs).gamma, make(**kwargs).gamma, rtol=1e-10
    )


# LOOKS WRONG: ep_r = ep' + j*ep'*tanD is stated, I would expect ep' - j*ep'*tanD, because a passive dielectric under exp(+jwt) has a negative imaginary part, as the Djordjevic formula's logarithm also gives for positive m.
# LOOKS WRONG: the Djordjevic ep_r(f) has j*f_epsilon inside the logarithm, I would expect j*f, because as written the permittivity does not depend on frequency.
# LOOKS WRONG: the examples pass tand= and f_Ep=, I would expect tanD= and f_ep= as in the signature, because the misspelled names can be swallowed by **kwargs and leave the dielectric lossless without any warning.
# LOOKS WRONG: A is given in dB/m/sqrt(Hz), I would expect dB/m at f_A, because A(f) = A*sqrt(f/f_A) has a dimensionless square root.
# NOT SETTLED: no formula is given for alpha_dielectric; which expression in ep_r, tanD and f should it follow, especially for the dispersive model?
# NOT SETTLED: with losses present, is beta_phase simply 2*pi*f*sqrt(Re(ep_r(f)))/c, or does it use the complex permittivity or the R and G terms of the RLGC model?
