import numpy as np
import pytest

from skrf.frequency import Frequency
from skrf.media.mline import MLine

ETA0 = 376.730313668  # impedance of free space, ohm


def make_freq(start=1, stop=10, npoints=5, unit="GHz"):
    return Frequency(start, stop, npoints, unit=unit)


def make_line(freq=None, **kwargs):
    params = dict(w=1e-3, h=1e-3, t=None, ep_r=4.5, tand=0,
                  disp="none", diel="frequencyinvariant")
    params.update(kwargs)
    return MLine(frequency=make_freq() if freq is None else freq, **params)


def hj_air(u):
    # Hammerstad-Jensen, strip in air:
    # F = 6 + (2pi - 6) exp(-(30.666/u)^0.7528)
    # Z01 = eta0/(2pi) ln(F/u + sqrt(1 + (2/u)^2))
    f = 6 + (2 * np.pi - 6) * np.exp(-((30.666 / u) ** 0.7528))
    return ETA0 / (2 * np.pi) * np.log(f / u + np.sqrt(1 + (2 / u) ** 2))


def hj_eeff(u, er):
    # a = 1 + ln((u^4 + (u/52)^2)/(u^4 + 0.432))/49 + ln(1 + (u/18.1)^3)/18.7
    # b = 0.564 ((er - 0.9)/(er + 3))^0.053
    # eeff = (er+1)/2 + (er-1)/2 (1 + 10/u)^(-a b)
    a = (1 + np.log((u**4 + (u / 52) ** 2) / (u**4 + 0.432)) / 49
         + np.log(1 + (u / 18.1) ** 3) / 18.7)
    b = 0.564 * ((er - 0.9) / (er + 3)) ** 0.053
    return (er + 1) / 2 + (er - 1) / 2 * (1 + 10 / u) ** (-a * b)


def schneider(u, er):
    # u < 1:  Zair = eta0/(2pi) ln(8/u + u/4)
    # u >= 1: Zair = eta0/(u + 2.42 - 0.44/u + (1 - 1/u)^6)
    # eeff = (er+1)/2 + (er-1)/2 / sqrt(1 + 10/u);  Z = Zair/sqrt(eeff)
    if u < 1:
        z_air = ETA0 / (2 * np.pi) * np.log(8 / u + u / 4)
    else:
        z_air = ETA0 / (u + 2.42 - 0.44 / u + (1 - 1 / u) ** 6)
    eeff = (er + 1) / 2 + (er - 1) / 2 / np.sqrt(1 + 10 / u)
    return z_air / np.sqrt(eeff)


def test_returns_one_value_per_frequency():
    z = make_line().z0_characteristic
    assert isinstance(z, np.ndarray)
    assert z.shape == (5,)


@pytest.mark.parametrize("u", [0.2, 1.0, 2.0, 5.0])
@pytest.mark.parametrize("er", [2.2, 4.5, 9.8])
def test_hammerstad_jensen_quasi_static(u, er):
    z = make_line(w=u * 1e-3, ep_r=er, model="hammerstadjensen").z0_characteristic
    expected = hj_air(u) / np.sqrt(hj_eeff(u, er))  # Z = Z01(u)/sqrt(eeff)
    np.testing.assert_allclose(z, expected, rtol=1e-4)


@pytest.mark.parametrize("u", [0.5, 2.0])
def test_schneider_quasi_static(u):
    z = make_line(w=u * 1e-3, model="schneider").z0_characteristic
    expected = schneider(u, 4.5)  # formula in schneider()
    np.testing.assert_allclose(z, expected, rtol=2e-3)


def test_air_substrate():
    z = make_line(ep_r=1.0).z0_characteristic
    expected = hj_air(1.0)  # er = 1 gives eeff = 1, so Z = Z01(1), about 126 ohm
    np.testing.assert_allclose(z, expected, rtol=1e-4)


@pytest.mark.parametrize("model", ["hammerstadjensen", "schneider", "wheeler"])
def test_impedance_depends_only_on_width_to_height_ratio(model):
    z1 = make_line(w=1e-3, h=1e-3, model=model).z0_characteristic
    z2 = make_line(w=3e-3, h=3e-3, model=model).z0_characteristic
    np.testing.assert_allclose(z1, z2, rtol=1e-10)  # both w/h = 1


@pytest.mark.parametrize("model", ["hammerstadjensen", "schneider", "wheeler"])
def test_wider_strip_has_lower_impedance(model):
    z = [make_line(w=w, model=model).z0_characteristic[0].real
         for w in (0.3e-3, 1e-3, 3e-3)]
    assert z[0] > z[1] > z[2] > 0


def test_zero_thickness_equals_no_thickness():
    z_none = make_line(t=None).z0_characteristic
    z_zero = make_line(t=0).z0_characteristic
    np.testing.assert_allclose(z_zero, z_none, rtol=1e-10)


def test_hammerstad_jensen_thickness_correction():
    u, th, er = 1.0, 0.035, 4.5  # th = t/h
    # du1 = th/pi ln(1 + 4e/(th coth^2(sqrt(6.517 u))))
    du1 = th / np.pi * np.log(
        1 + 4 * np.e / (th / np.tanh(np.sqrt(6.517 * u)) ** 2))
    # dur = du1 (1 + 1/cosh(sqrt(er - 1)))/2
    ur = u + du1 * (1 + 1 / np.cosh(np.sqrt(er - 1))) / 2
    expected = hj_air(ur) / np.sqrt(hj_eeff(ur, er))  # Z = Z01(ur)/sqrt(eeff(ur))
    z = make_line(t=35e-6).z0_characteristic
    np.testing.assert_allclose(z, expected, rtol=1e-4)


def test_hammerstad_jensen_dispersion():
    u, er, h = 1.0, 4.5, 1e-3
    freq = make_freq(1, 20, 5)
    z_static = hj_air(u) / np.sqrt(hj_eeff(u, er))
    e_static = hj_eeff(u, er)
    mu0 = 4e-7 * np.pi
    fp = z_static / (2 * mu0 * h)  # fp = Z/(2 mu0 h)
    # G = pi^2/12 (er-1)/eeff sqrt(2 pi Z/eta0)
    g = np.pi**2 / 12 * (er - 1) / e_static * np.sqrt(2 * np.pi * z_static / ETA0)
    # eeff(f) = er - (er - eeff)/(1 + G (f/fp)^2)
    e_f = er - (er - e_static) / (1 + g * (freq.f / fp) ** 2)
    # Z(f) = Z sqrt(eeff/eeff(f)) (eeff(f) - 1)/(eeff - 1)
    expected = z_static * np.sqrt(e_static / e_f) * (e_f - 1) / (e_static - 1)
    z = make_line(freq=freq, disp="hammerstadjensen").z0_characteristic
    np.testing.assert_allclose(z, expected, rtol=1e-4)


@pytest.mark.parametrize("disp", ["hammerstadjensen", "kirschningjansen",
                                  "kobayashi", "schneider", "yamashita", "none"])
def test_dispersion_tends_to_quasi_static_at_low_frequency(disp):
    z = make_line(freq=make_freq(1, 2, 2, "kHz"), disp=disp).z0_characteristic
    expected = hj_air(1.0) / np.sqrt(hj_eeff(1.0, 4.5))  # zero-frequency value
    np.testing.assert_allclose(z, expected, rtol=1e-3)


@pytest.mark.parametrize("disp", ["kobayashi", "yamashita"])
def test_qucs_mode_keeps_quasi_static_impedance(disp):
    z = make_line(freq=make_freq(1, 30, 4), disp=disp,
                  compatibility_mode="qucs").z0_characteristic
    expected = hj_air(1.0) / np.sqrt(hj_eeff(1.0, 4.5))  # not dispersed
    np.testing.assert_allclose(z, expected, rtol=1e-4)


def test_lossy_dielectric_gives_complex_impedance():
    z = make_line(tand=0.02, model="schneider").z0_characteristic
    # er = 4.5 (1 - 0.02j); eeff is linear in er, so Z = Zair/sqrt(eeff(er))
    expected = schneider(1.0, 4.5 * (1 - 0.02j))
    np.testing.assert_allclose(z.real, expected.real, rtol=2e-3)
    np.testing.assert_allclose(z.imag, expected.imag, rtol=1e-2)


def test_qucs_mode_impedance_is_real():
    z = make_line(tand=0.02, compatibility_mode="qucs").z0_characteristic
    np.testing.assert_allclose(np.imag(z), 0, atol=1e-12)


def test_djordjevic_matches_given_values_at_measurement_frequency():
    freq = make_freq(1, 1, 1)
    kwargs = dict(freq=freq, tand=0.02, f_epr_tand=1e9)
    z_wide = make_line(diel="djordjevicsvensson", **kwargs).z0_characteristic
    z_inv = make_line(diel="frequencyinvariant", **kwargs).z0_characteristic
    # at f = f_epr_tand the model must reproduce ep_r = 4.5 and tand = 0.02
    np.testing.assert_allclose(z_wide, z_inv, rtol=1e-6)


def test_djordjevic_impedance_rises_with_frequency():
    z = make_line(freq=make_freq(0.1, 100, 6), tand=0.02,
                  diel="djordjevicsvensson").z0_characteristic
    # causal lossy dielectric: ep_r falls with f, so Z ~ 1/sqrt(eeff) rises
    assert np.all(np.diff(z.real) > 0)


def test_port_impedance_does_not_change_characteristic_impedance():
    z = make_line(z0_port=75).z0_characteristic
    expected = hj_air(1.0) / np.sqrt(hj_eeff(1.0, 4.5))  # z0_port only renormalises
    np.testing.assert_allclose(z, expected, rtol=1e-4)


# LOOKS WRONG: "QUCS mode is the default", but the signature has compatibility_mode=None and QUCS behaviour applies only when it is set to 'qucs'; the note should say which behaviour None gives.
# LOOKS WRONG: rho is given in "ohm / m", but resistivity is in ohm·m (the default 1.68e-8 is copper in ohm·m).
# LOOKS WRONG: [Wheeler1942] is cited for the quasi-static 'wheeler' model, but its title is "Formulas for the Skin Effect", which concerns conductor loss rather than microstrip impedance.
# LOOKS WRONG: [Kirschning] is given as Electronics Letters vol. 8, Mar. 1982, but I would expect vol. 18, since vol. 8 dates from 1972.
# NOT SETTLED: z0_override is said to override the media's z0, so should z0_characteristic return the override or still the computed microstrip impedance?
# NOT SETTLED: the 'wheeler' model cites two papers and gives no formula, so which expression should its impedance values follow?
