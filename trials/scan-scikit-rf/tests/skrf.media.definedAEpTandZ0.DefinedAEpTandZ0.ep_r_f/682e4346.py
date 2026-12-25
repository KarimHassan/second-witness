import numpy as np
import pytest

from skrf.frequency import Frequency
from skrf.media.definedAEpTandZ0 import DefinedAEpTandZ0

# Sign convention used below: a passive dielectric has eps = eps' * (1 - j*tand).
# The docstring prints "+ j", but its own Djordjevic/Svensson expression with a
# permittivity that falls towards eps_inf gives a negative imaginary part
# (see the LOOKS WRONG notes at the end).


def _freq():
    # 1, 2, ..., 10 GHz
    return Frequency(1, 10, 10, unit="GHz")


def _eps(media):
    # A scalar result and a per-frequency array are both accepted.
    return np.broadcast_to(media.ep_r_f, media.frequency.f.shape)


def _expected_ds(f, ep, tand, f_low, f_high, f_ep):
    # eps(f) = eps_inf + m*ln((f_high + j f)/(f_low + j f))
    # eps(f_ep) = ep - j*ep*tand, therefore
    # m = -ep*tand / Im(k), eps_inf = ep - m*Re(k), k = ln(...) at f_ep
    k = np.log((f_high + 1j * f_ep) / (f_low + 1j * f_ep))
    m = -ep * tand / k.imag
    eps_inf = ep - m * k.real
    return eps_inf + m * np.log((f_high + 1j * f) / (f_low + 1j * f))


def test_default_is_vacuum_like():
    media = DefinedAEpTandZ0(_freq())
    # ep_r = 1, tanD = 0 -> 1 - j*1*0 = 1
    np.testing.assert_allclose(_eps(media), 1.0 + 0.0j, rtol=1e-12)


def test_frequency_invariant_value():
    media = DefinedAEpTandZ0(_freq(), ep_r=3.0, tanD=0.02)
    # 3 - j*3*0.02 = 3 - 0.06j at every frequency
    np.testing.assert_allclose(_eps(media), 3.0 - 0.06j, rtol=1e-12)


def test_frequency_invariant_lossless():
    media = DefinedAEpTandZ0(_freq(), ep_r=4.4, tanD=0.0)
    # 4.4 - j*4.4*0 = 4.4
    np.testing.assert_allclose(_eps(media), 4.4 + 0.0j, rtol=1e-12)


def test_frequency_invariant_array_inputs():
    ep = np.linspace(2.0, 2.9, 10)
    tand = np.linspace(0.001, 0.010, 10)
    media = DefinedAEpTandZ0(_freq(), ep_r=ep, tanD=tand)
    # element-wise: ep - j*ep*tand
    np.testing.assert_allclose(_eps(media), ep - 1j * ep * tand, rtol=1e-12)


def test_ds_matches_specification_at_default_f_ep():
    media = DefinedAEpTandZ0(_freq(), ep_r=4.0, tanD=0.02,
                             model="djordjevicsvensson")
    # default f_ep = 1 GHz is index 0: 4 - j*4*0.02 = 4 - 0.08j
    np.testing.assert_allclose(_eps(media)[0], 4.0 - 0.08j, rtol=1e-10)


def test_ds_matches_specification_at_custom_f_ep():
    media = DefinedAEpTandZ0(_freq(), ep_r=3.5, tanD=0.01, f_ep=5e9,
                             model="djordjevicsvensson")
    # 5 GHz is index 4: 3.5 - j*3.5*0.01 = 3.5 - 0.035j
    np.testing.assert_allclose(_eps(media)[4], 3.5 - 0.035j, rtol=1e-10)


def test_ds_hand_computed_value_at_10_ghz():
    media = DefinedAEpTandZ0(_freq(), ep_r=4.0, tanD=0.02,
                             model="djordjevicsvensson")
    # k(1 GHz)  = 6.907756 - 1.569795j
    # m         = 0.08 / 1.569795 = 0.050962
    # eps_inf   = 4 - 0.050962*6.907756 = 3.647967
    # k(10 GHz) = 4.605220 - 1.560797j
    # eps       = 3.647967 + 0.050962*k(10 GHz) = 3.882659 - 0.079541j
    np.testing.assert_allclose(_eps(media)[-1].real, 3.882659, rtol=1e-5)
    np.testing.assert_allclose(_eps(media)[-1].imag, -0.079541, rtol=1e-4)


@pytest.mark.parametrize("f_low, f_high, f_ep", [
    (1e3, 1e12, 1e9),
    (1e5, 1e11, 3e9),
    (1e8, 2e10, 2e9),
])
def test_ds_full_band(f_low, f_high, f_ep):
    freq = _freq()
    media = DefinedAEpTandZ0(freq, ep_r=4.2, tanD=0.015, f_low=f_low,
                             f_high=f_high, f_ep=f_ep,
                             model="djordjevicsvensson")
    expected = _expected_ds(freq.f, 4.2, 0.015, f_low, f_high, f_ep)
    np.testing.assert_allclose(_eps(media), expected, rtol=1e-10)


def test_ds_is_passive_and_real_part_decreases():
    media = DefinedAEpTandZ0(_freq(), ep_r=4.0, tanD=0.02,
                             model="djordjevicsvensson")
    eps = _eps(media)
    assert np.all(eps.imag < 0)
    assert np.all(np.diff(eps.real) < 0)


def test_ds_lossless_has_no_dispersion():
    media = DefinedAEpTandZ0(_freq(), ep_r=2.2, tanD=0.0,
                             model="djordjevicsvensson")
    # m = -2.2*0/Im(k) = 0 -> eps = eps_inf = 2.2
    np.testing.assert_allclose(_eps(media), 2.2 + 0.0j, rtol=1e-12)


# LOOKS WRONG: eps_r = eps' + j*eps'*tand (both models), expected eps' - j*eps'*tand, because a passive dielectric under exp(+jwt), including the stated Djordjevic/Svensson logarithm with falling permittivity, has a negative imaginary part; the tests use the minus sign.
# LOOKS WRONG: the dispersion formula for eps_r(f) has j*f_epsilon inside the logarithm, expected j*f, because as written it does not depend on frequency.
# LOOKS WRONG: the examples pass tand= and f_Ep=, expected tanD= and f_ep=, because the signature uses those names and **kwargs may silently ignore the misspelled ones, leaving the loss at zero.
# LOOKS WRONG: A is given in dB/m/sqrt(Hz), expected dB/m (at f_A), because A(f) = A*sqrt(f/f_A) multiplies A by a dimensionless ratio.
