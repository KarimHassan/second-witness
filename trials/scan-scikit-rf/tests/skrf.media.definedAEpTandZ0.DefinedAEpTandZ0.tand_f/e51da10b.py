import numpy as np
import pytest

from skrf.frequency import Frequency
from skrf.media.definedAEpTandZ0 import DefinedAEpTandZ0


def ds_tand(f, ep_r, tanD, f_low, f_high, f_ep):
    # Documented model: eps(f) = eps_inf + m*ln((f_high + j f)/(f_low + j f))
    # Re ln = 0.5*ln((f_high^2 + f^2)/(f_low^2 + f^2))
    # Im ln = atan(f/f_high) - atan(f/f_low), which is negative
    # Passive dielectric, eps = eps' - j eps'', matched at f_ep:
    #   m = -ep_r*tanD / Im ln(f_ep)
    #   eps'(f) = ep_r + m*(Re ln(f) - Re ln(f_ep))
    #   eps''(f) = -m*Im ln(f)
    #   tand(f) = eps''(f)/eps'(f)
    f = np.asarray(f, dtype=float)

    def re_ln(x):
        return 0.5 * np.log((f_high**2 + x**2) / (f_low**2 + x**2))

    def im_ln(x):
        return np.arctan(x / f_high) - np.arctan(x / f_low)

    m = -ep_r * tanD / im_ln(f_ep)
    return -m * im_ln(f) / (ep_r + m * (re_ln(f) - re_ln(f_ep)))


@pytest.mark.parametrize("tanD", [0.001, 0.02, 0.5])
def test_tand_f_invariant_model_returns_tanD(tanD):
    freq = Frequency(1, 10, 11, unit="ghz")
    media = DefinedAEpTandZ0(frequency=freq, ep_r=3.0, tanD=tanD)
    # eps = 3 with imaginary magnitude 3*tanD, so tand = 3*tanD/3 = tanD
    np.testing.assert_allclose(media.tand_f, tanD, rtol=1e-12)


def test_tand_f_default_tanD_is_zero():
    freq = Frequency(1, 10, 5, unit="ghz")
    media = DefinedAEpTandZ0(frequency=freq, ep_r=3.0)
    # default tanD = 0.0, so the loss factor is 0
    np.testing.assert_allclose(media.tand_f, 0.0, atol=1e-15)


def test_tand_f_invariant_model_ignores_conductor_loss_and_impedance():
    freq = Frequency(1, 10, 5, unit="ghz")
    media = DefinedAEpTandZ0(
        frequency=freq, A=2.0, f_A=1e9, ep_r=4.4, tanD=0.015, z0=75.0
    )
    # A and z0 do not enter the permittivity, so tand = tanD = 0.015
    np.testing.assert_allclose(media.tand_f, 0.015, rtol=1e-12)


def test_tand_f_invariant_model_array_tanD():
    freq = Frequency(1, 3, 3, unit="ghz")
    tanD = np.array([0.01, 0.02, 0.03])
    media = DefinedAEpTandZ0(frequency=freq, ep_r=3.0, tanD=tanD)
    # pointwise: tand(f_i) = tanD_i
    np.testing.assert_allclose(media.tand_f, [0.01, 0.02, 0.03], rtol=1e-12)


def test_tand_f_djordjevic_equals_tanD_at_default_f_ep():
    freq = Frequency(1, 1, 1, unit="ghz")
    media = DefinedAEpTandZ0(
        frequency=freq, ep_r=4.0, tanD=0.02, model="djordjevicsvensson"
    )
    # tanD is specified at f_ep = 1e9 Hz by default, so tand(1 GHz) = 0.02
    np.testing.assert_allclose(media.tand_f, 0.02, rtol=1e-9)


def test_tand_f_djordjevic_equals_tanD_at_custom_f_ep():
    freq = Frequency(5, 5, 1, unit="ghz")
    media = DefinedAEpTandZ0(
        frequency=freq, ep_r=3.5, tanD=0.01, f_low=1e4, f_high=1e11,
        f_ep=5e9, model="djordjevicsvensson",
    )
    # evaluated at f = f_ep = 5e9 Hz, so tand = tanD = 0.01
    np.testing.assert_allclose(media.tand_f, 0.01, rtol=1e-9)


def test_tand_f_djordjevic_value_below_f_ep():
    freq = Frequency(1, 1, 1, unit="mhz")
    media = DefinedAEpTandZ0(
        frequency=freq, ep_r=4.0, tanD=0.02, model="djordjevicsvensson"
    )
    # f_low=1e3, f_high=1e12, f_ep=1e9, f=1e6
    # Re ln(f_ep) = 6.907756, Im ln(f_ep) = -1.569796
    # m = 4*0.02/1.569796 = 0.050962
    # Re ln(1e6) = 13.815510, Im ln(1e6) = -1.569796
    # eps' = 4 + 0.050962*(13.815510 - 6.907756) = 4.352033
    # eps'' = 0.050962*1.569796 = 0.080000
    # tand = 0.080000/4.352033 = 0.018382
    np.testing.assert_allclose(media.tand_f, 0.018382, rtol=1e-4)


@pytest.mark.parametrize(
    "ep_r, tanD, f_low, f_high, f_ep",
    [
        (4.0, 0.02, 1e3, 1e12, 1e9),
        (2.2, 0.001, 1e4, 1e11, 1e10),
        (9.8, 0.1, 1e2, 1e13, 1e8),
    ],
)
def test_tand_f_djordjevic_over_band(ep_r, tanD, f_low, f_high, f_ep):
    freq = Frequency(0.1, 20, 50, unit="ghz")
    media = DefinedAEpTandZ0(
        frequency=freq, ep_r=ep_r, tanD=tanD, f_low=f_low, f_high=f_high,
        f_ep=f_ep, model="djordjevicsvensson",
    )
    # 50 linear points from 1e8 to 2e10 Hz; arithmetic is in ds_tand
    f = np.linspace(0.1e9, 20e9, 50)
    expected = ds_tand(f, ep_r, tanD, f_low, f_high, f_ep)
    np.testing.assert_allclose(media.tand_f, expected, rtol=1e-9)


@pytest.mark.parametrize("model", ["frequencyinvariant", "djordjevicsvensson"])
def test_tand_f_is_consistent_with_ep_r_f(model):
    freq = Frequency(1, 20, 20, unit="ghz")
    media = DefinedAEpTandZ0(frequency=freq, ep_r=3.0, tanD=0.02, model=model)
    ep = np.asarray(media.ep_r_f)
    # loss tangent = |Im(eps)| / Re(eps), positive for a lossy dielectric
    expected = np.abs(ep.imag) / ep.real
    np.testing.assert_allclose(media.tand_f * np.ones(20), expected * np.ones(20), rtol=1e-12)


# LOOKS WRONG: eps_r = ep_r + j*ep_r*tanD, I would expect ep_r - j*ep_r*tanD, since a passive dielectric has a negative imaginary part under the j*omega convention and "+j" makes m negative in the Djordjevic formula (the off-f_ep tests assume "-j").
# LOOKS WRONG: eps_r(f) = eps_inf + m*ln((f_high + j f_eps)/(f_low + j f_eps)), I would expect j*f in both places, since as written the right side does not depend on f.
# LOOKS WRONG: the examples pass tand= and f_Ep=, I would expect tanD= and f_ep=, since those are the signature names and **kwargs may silently swallow the misspelled ones.
# LOOKS WRONG: A is in dB/m/sqrt(Hz), I would expect dB/m at frequency f_A, since A(f) = A*sqrt(f/f_A) has a dimensionless square root.
