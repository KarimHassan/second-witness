import numpy as np
import pytest

from skrf.frequency import Frequency
from skrf.media.mline import MLine

ETA0 = 376.730313  # free-space wave impedance, ohm
MODELS = ["hammerstadjensen", "schneider", "wheeler"]


def quasi_static(ep_r, w, h, t, model):
    line = MLine(Frequency(1, 2, 3, unit="GHz"))
    return line.analyse_quasi_static(ep_r, w, h, t, model)


def z_and_ep(ep_r, w, h, t, model):
    result = quasi_static(ep_r, w, h, t, model)
    return np.real(result[0]), np.real(result[1])


def hj_z_air(u):
    # Hammerstad-Jensen, strip in air, u = w/h:
    # f = 6 + (2*pi - 6) * exp(-(30.666/u)**0.7528)
    # Z01 = eta0/(2*pi) * ln(f/u + sqrt(1 + (2/u)**2))
    f = 6 + (2 * np.pi - 6) * np.exp(-((30.666 / u) ** 0.7528))
    return ETA0 / (2 * np.pi) * np.log(f / u + np.sqrt(1 + (2 / u) ** 2))


def hj_ep(u, ep_r):
    # a = 1 + ln((u^4 + (u/52)^2)/(u^4 + 0.432))/49 + ln(1 + (u/18.1)^3)/18.7
    # b = 0.564 * ((er - 0.9)/(er + 3))^0.053
    # ee = (er+1)/2 + (er-1)/2 * (1 + 10/u)^(-a*b)
    a = (1 + np.log((u**4 + (u / 52) ** 2) / (u**4 + 0.432)) / 49
         + np.log(1 + (u / 18.1) ** 3) / 18.7)
    b = 0.564 * ((ep_r - 0.9) / (ep_r + 3)) ** 0.053
    return (ep_r + 1) / 2 + (ep_r - 1) / 2 * (1 + 10 / u) ** (-a * b)


@pytest.mark.parametrize("ep_r", [2.2, 4.5, 9.8])
@pytest.mark.parametrize("u", [0.2, 1.0, 1.875, 5.0])
def test_hammerstad_jensen_zero_thickness(ep_r, u):
    h = 1.6e-3
    z, ep = z_and_ep(ep_r, u * h, h, None, "hammerstadjensen")
    # ep = ee(u, er), Z = Z01(u)/sqrt(ee)
    expected_ep = hj_ep(u, ep_r)
    expected_z = hj_z_air(u) / np.sqrt(expected_ep)
    np.testing.assert_allclose(ep, expected_ep, rtol=1e-4)
    np.testing.assert_allclose(z, expected_z, rtol=1e-4)


@pytest.mark.parametrize("u", [0.5, 2.0])
def test_hammerstad_jensen_finite_thickness(u):
    ep_r, h, t = 4.5, 1.6e-3, 35e-6
    tn = t / h
    # du1 = tn/pi * ln(1 + 4e/(tn * coth(sqrt(6.517u))^2))
    du1 = tn / np.pi * np.log(
        1 + 4 * np.e * np.tanh(np.sqrt(6.517 * u)) ** 2 / tn)
    # dur = du1/2 * (1 + 1/cosh(sqrt(er - 1)))
    dur = du1 / 2 * (1 + 1 / np.cosh(np.sqrt(ep_r - 1)))
    u1, ur = u + du1, u + dur
    # Z = Z01(ur)/sqrt(ee(ur)); ep = ee(ur) * (Z01(u1)/Z01(ur))^2
    expected_z = hj_z_air(ur) / np.sqrt(hj_ep(ur, ep_r))
    expected_ep = hj_ep(ur, ep_r) * (hj_z_air(u1) / hj_z_air(ur)) ** 2

    z, ep = z_and_ep(ep_r, u * h, h, t, "hammerstadjensen")
    np.testing.assert_allclose(z, expected_z, rtol=1e-4)
    np.testing.assert_allclose(ep, expected_ep, rtol=1e-4)


@pytest.mark.parametrize("u", [0.5, 2.0, 5.0])
def test_schneider_zero_thickness(u):
    ep_r, h = 4.5, 1.6e-3
    # ep = (er+1)/2 + (er-1)/2 / sqrt(1 + 10/u)
    expected_ep = (ep_r + 1) / 2 + (ep_r - 1) / 2 / np.sqrt(1 + 10 / u)
    if u < 1:
        # Z_air = eta0/(2*pi) * ln(8/u + u/4)
        z_air = ETA0 / (2 * np.pi) * np.log(8 / u + u / 4)
    else:
        # Z_air = eta0 / (u + 2.42 - 0.44/u + (1 - 1/u)^6)
        z_air = ETA0 / (u + 2.42 - 0.44 / u + (1 - 1 / u) ** 6)
    expected_z = z_air / np.sqrt(expected_ep)

    z, ep = z_and_ep(ep_r, u * h, h, None, "schneider")
    np.testing.assert_allclose(ep, expected_ep, rtol=1e-4)
    np.testing.assert_allclose(z, expected_z, rtol=1e-4)


@pytest.mark.parametrize("ep_r", [2.2, 4.5, 9.8])
@pytest.mark.parametrize("u", [0.5, 1.0, 2.0, 5.0])
def test_wheeler_agrees_with_hammerstad_jensen(ep_r, u):
    h = 1.6e-3
    z, ep = z_and_ep(ep_r, u * h, h, None, "wheeler")
    # Reference: Z = Z01(u)/sqrt(ee), ep = ee. Both models approximate the
    # same line, so allow a few percent between them.
    expected_ep = hj_ep(u, ep_r)
    expected_z = hj_z_air(u) / np.sqrt(expected_ep)
    np.testing.assert_allclose(z, expected_z, rtol=0.03)
    np.testing.assert_allclose(ep, expected_ep, rtol=0.05)


@pytest.mark.parametrize("model", MODELS)
def test_air_substrate_has_unit_effective_permittivity(model):
    _, ep = z_and_ep(1.0, 3e-3, 1.6e-3, None, model)
    # er = 1: the whole field is in air, so ep_reff = 1
    np.testing.assert_allclose(ep, 1.0, rtol=1e-6)


@pytest.mark.parametrize("model", MODELS)
def test_effective_permittivity_is_bounded(model):
    _, ep = z_and_ep(4.5, 3e-3, 1.6e-3, None, model)
    # field is shared between air (1) and substrate (4.5)
    assert np.all(ep > 1.0)
    assert np.all(ep < 4.5)


@pytest.mark.parametrize("model", MODELS)
def test_zero_thickness_equals_no_thickness(model):
    z_none, ep_none = z_and_ep(4.5, 3e-3, 1.6e-3, None, model)
    z_zero, ep_zero = z_and_ep(4.5, 3e-3, 1.6e-3, 0, model)
    # t = 0 adds nothing to w
    np.testing.assert_allclose(z_zero, z_none, rtol=1e-10)
    np.testing.assert_allclose(ep_zero, ep_none, rtol=1e-10)


@pytest.mark.parametrize("model", MODELS)
def test_thickness_lowers_impedance(model):
    z_thin, _ = z_and_ep(4.5, 3e-3, 1.6e-3, None, model)
    z_thick, _ = z_and_ep(4.5, 3e-3, 1.6e-3, 35e-6, model)
    # a wider effective strip has more capacitance, so lower Z
    assert np.all(z_thick < z_thin)


@pytest.mark.parametrize("model", MODELS)
def test_wider_strip_lowers_impedance(model):
    z = [z_and_ep(4.5, w, 1.6e-3, None, model)[0]
         for w in (0.5e-3, 1e-3, 3e-3, 8e-3)]
    assert np.all(np.diff(z) < 0)


@pytest.mark.parametrize("model", MODELS)
def test_scale_invariance(model):
    z1, ep1 = z_and_ep(4.5, 3e-3, 1.6e-3, 35e-6, model)
    z2, ep2 = z_and_ep(4.5, 30e-3, 16e-3, 350e-6, model)
    # quasi-static values depend only on w/h and t/h
    np.testing.assert_allclose(z2, z1, rtol=1e-8)
    np.testing.assert_allclose(ep2, ep1, rtol=1e-8)


@pytest.mark.parametrize("model", MODELS)
def test_array_permittivity_matches_scalar_calls(model):
    ep_r = np.array([2.2, 4.5, 9.8])
    z, ep = z_and_ep(ep_r, 3e-3, 1.6e-3, None, model)
    for i, value in enumerate(ep_r):
        z_i, ep_i = z_and_ep(value, 3e-3, 1.6e-3, None, model)
        np.testing.assert_allclose(z[i], z_i, rtol=1e-10)
        np.testing.assert_allclose(ep[i], ep_i, rtol=1e-10)


# LOOKS WRONG: "Returns" lists only zl_eff and ep_reff, I would expect the effective width as a third value, because the description says it is calculated and analyse_dispersion takes w_eff.
# LOOKS WRONG: rho is given in "ohm / m", I would expect ohm·m, because resistivity is resistance times length (the default 1.68e-8 is copper in ohm·m).
# LOOKS WRONG: the note says "QUCS mode is the default", I would expect it to say ADS or no compatibility mode, because compatibility_mode defaults to None and only 'qucs' is described as enabling QUCS behaviour.
# LOOKS WRONG: defaults w=3 and h=1.6 are documented in m, I would expect 3e-3 and 1.6e-3, because these values look like millimetres for a microstrip substrate.
# LOOKS WRONG: Wheeler1942 "Formulas for the Skin Effect" is cited for the Wheeler quasi-static model, I would expect only Wheeler1977 or a strip-line paper, because the 1942 title concerns conductor loss.
