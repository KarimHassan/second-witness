import numpy as np
import pytest

from skrf.frequency import Frequency
from skrf.media.definedAEpTandZ0 import DefinedAEpTandZ0

NPOINTS = 10
MODELS = ["frequencyinvariant", "djordjevicsvensson"]


def make_frequency():
    # 1, 2, ..., 10 GHz, so index 4 is 5 GHz
    return Frequency(1, 10, NPOINTS, unit="ghz")


def alpha_d(**kwargs):
    media = DefinedAEpTandZ0(frequency=make_frequency(), **kwargs)
    # accept a scalar or a per-frequency array
    return np.broadcast_to(np.asarray(media.alpha_dielectric), (NPOINTS,))


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("ep_r", [1.0, 3.0, 10.2])
def test_lossless_dielectric_has_no_dielectric_loss(model, ep_r):
    # tanD = 0 means no imaginary permittivity: ep_r * 0 = 0, so loss = 0
    result = alpha_d(ep_r=ep_r, tanD=0.0, model=model)
    np.testing.assert_allclose(result, 0.0, rtol=0, atol=1e-12)


@pytest.mark.parametrize("model", MODELS)
def test_conductor_loss_alone_gives_no_dielectric_loss(model):
    # A describes conductor loss only; with tanD = 0 dielectric loss = 0
    result = alpha_d(A=5.0, f_A=1e9, ep_r=3.0, tanD=0.0, model=model)
    np.testing.assert_allclose(result, 0.0, rtol=0, atol=1e-12)


@pytest.mark.parametrize("model", MODELS)
def test_lossy_dielectric_has_real_positive_loss(model):
    result = alpha_d(ep_r=3.0, tanD=0.02, model=model)
    # tanD = 0.02 > 0, so a passive dielectric must dissipate: loss > 0
    np.testing.assert_allclose(np.imag(result), 0.0, rtol=0, atol=1e-12)
    assert np.all(np.real(result) > 0)


@pytest.mark.parametrize("model", MODELS)
def test_loss_increases_with_loss_tangent(model):
    low = alpha_d(ep_r=3.0, tanD=0.002, model=model)
    high = alpha_d(ep_r=3.0, tanD=0.02, model=model)
    # same ep_r, 0.02 > 0.002, so the second dielectric is lossier
    assert np.all(np.real(high) > np.real(low))


@pytest.mark.parametrize("model", MODELS)
def test_conductor_parameters_do_not_change_dielectric_loss(model):
    without = alpha_d(A=0.0, ep_r=3.0, tanD=0.02, model=model)
    with_conductor = alpha_d(A=5.0, f_A=1e9, ep_r=3.0, tanD=0.02, model=model)
    # A and f_A enter only the conductor term: difference = 0
    np.testing.assert_allclose(with_conductor, without, rtol=1e-12)


def test_port_impedance_does_not_change_dielectric_loss():
    raw = alpha_d(ep_r=3.0, tanD=0.02)
    renormalized = alpha_d(ep_r=3.0, tanD=0.02, z0_port=75.0)
    # z0_port only renormalizes generated networks: difference = 0
    np.testing.assert_allclose(renormalized, raw, rtol=1e-12)


@pytest.mark.parametrize("ep_r, tanD", [(3.0, 0.02), (4.4, 0.001)])
def test_djordjevic_matches_invariant_at_specification_frequency(ep_r, tanD):
    invariant = alpha_d(ep_r=ep_r, tanD=tanD)
    dispersive = alpha_d(
        ep_r=ep_r, tanD=tanD, f_ep=5e9, model="djordjevicsvensson"
    )
    # at f = f_ep = 5 GHz (index 4) both models have
    # the same permittivity, set by ep_r and tanD, hence the same loss
    np.testing.assert_allclose(dispersive[4], invariant[4], rtol=1e-6)


def test_array_loss_tangent_is_applied_per_frequency():
    tanD = np.linspace(0.0, 0.027, NPOINTS)  # 0, 0.003, ..., 0.027
    result = alpha_d(ep_r=3.0, tanD=tanD)
    for index, value in enumerate(tanD):
        # point i must equal a constant-tanD medium with tanD[i], at point i
        expected = alpha_d(ep_r=3.0, tanD=float(value))[index]
        np.testing.assert_allclose(result[index], expected, rtol=1e-12, atol=1e-12)


# LOOKS WRONG: the examples pass `tand=` and `f_Ep=`, but the parameters are `tanD` and `f_ep`; the misspelled names would likely be absorbed by **kwargs, silently leaving the dielectric lossless.
# LOOKS WRONG: the Djordjevic formula uses f_epsilon inside the logarithm for ep_r(f), so it does not depend on f; I would expect ln((f_high + j f)/(f_low + j f)).
# LOOKS WRONG: the complex permittivity is given as ep' + j ep' tand; with the j omega convention used in the RLGC equations, a passive dielectric should be ep' - j ep' tand.
# LOOKS WRONG: A is given in dB/m/sqrt(Hz), but A(f) = A sqrt(f/f_A) has a dimensionless ratio, so A should be in dB/m, specified at f_A.
# NOT SETTLED: alpha_dielectric has no stated formula or unit (Np/m or dB/m); what exactly should it return in terms of frequency, ep_r and tanD?
# NOT SETTLED: in L and C, is sqrt(ep_r) taken of the complex ep_r(f), its real part at each frequency, or the nominal input ep_r?
