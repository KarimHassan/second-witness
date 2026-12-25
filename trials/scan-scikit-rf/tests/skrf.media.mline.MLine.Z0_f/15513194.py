import warnings

import numpy as np
import pytest

from skrf.frequency import Frequency
from skrf.media.mline import MLine

NPOINTS = 5
MODELS = ["hammerstadjensen", "schneider", "wheeler"]
DISPERSIONS = [
    "hammerstadjensen",
    "kirschningjansen",
    "kobayashi",
    "schneider",
    "yamashita",
    "none",
]


def make_line(**kwargs):
    params = dict(w=3e-3, h=1.6e-3, t=35e-6, ep_r=4.5, tand=0.02)
    params.update(kwargs)
    frequency = Frequency(1, 10, NPOINTS, unit="GHz")
    return MLine(frequency=frequency, **params)


def read_z0_f(line):
    # The property is deprecated, so a warning is tolerated but not required.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return line.Z0_f


def quasi_static_z(**kwargs):
    params = dict(disp="none", diel="frequencyinvariant", tand=0)
    params.update(kwargs)
    return np.real(read_z0_f(make_line(**params)))


def test_z0_f_returns_ndarray_with_one_value_per_frequency():
    z = read_z0_f(make_line())
    assert isinstance(z, np.ndarray)
    # 5 frequency points -> 5 impedance values
    assert z.shape == (NPOINTS,)


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("disp", DISPERSIONS)
def test_z0_f_is_alias_of_characteristic_impedance(model, disp):
    line = make_line(model=model, disp=disp)
    # alias: expected value is z0_characteristic itself
    np.testing.assert_allclose(read_z0_f(line), line.z0_characteristic)


@pytest.mark.parametrize("compatibility_mode", [None, "qucs"])
def test_z0_f_is_alias_in_each_compatibility_mode(compatibility_mode):
    line = make_line(compatibility_mode=compatibility_mode)
    # alias: expected value is z0_characteristic itself
    np.testing.assert_allclose(read_z0_f(line), line.z0_characteristic)


def test_z0_f_is_independent_of_port_impedance():
    # z0_port only renormalizes generated networks, so the expected
    # characteristic impedance is the same as without it
    np.testing.assert_allclose(
        read_z0_f(make_line(z0_port=75)), read_z0_f(make_line())
    )


@pytest.mark.parametrize("disp", DISPERSIONS)
def test_z0_f_is_real_in_qucs_mode_with_dielectric_loss(disp):
    z = read_z0_f(make_line(disp=disp, compatibility_mode="qucs"))
    # "real (no imaginary part due to tand)" -> Im(z) = 0
    np.testing.assert_allclose(np.imag(z), 0, atol=1e-12)


def test_z0_f_is_complex_outside_qucs_mode_with_dielectric_loss():
    z = read_z0_f(make_line(disp="none", diel="frequencyinvariant", tand=0.02))
    # a real-only result is listed as QUCS behaviour, so here |Im(z)| > 0
    assert np.all(np.abs(np.imag(z)) > 0)


def test_z0_f_without_any_dispersion_is_constant_over_frequency():
    z = quasi_static_z()
    # no line or dielectric dispersion -> every point equals the first
    np.testing.assert_allclose(z, z[0])


@pytest.mark.parametrize("disp", ["kobayashi", "yamashita"])
def test_z0_f_qucs_keeps_quasi_static_impedance(disp):
    common = dict(diel="frequencyinvariant", compatibility_mode="qucs")
    dispersed = read_z0_f(make_line(disp=disp, **common))
    static = read_z0_f(make_line(disp="none", **common))
    # documented: expected = quasi-static impedance (no dispersion)
    np.testing.assert_allclose(dispersed, static)


@pytest.mark.parametrize("model", MODELS)
def test_z0_f_decreases_with_wider_strip(model):
    narrow = quasi_static_z(model=model, w=1e-3)
    wide = quasi_static_z(model=model, w=3e-3)
    # more capacitance per length with 3 mm than 1 mm -> Z(3 mm) < Z(1 mm)
    assert np.all(wide < narrow)


@pytest.mark.parametrize("model", MODELS)
def test_z0_f_decreases_with_higher_permittivity(model):
    low = quasi_static_z(model=model, ep_r=2.2)
    high = quasi_static_z(model=model, ep_r=9.8)
    # Z scales roughly as 1/sqrt(ep_eff) -> Z(9.8) < Z(2.2)
    assert np.all(high < low)


@pytest.mark.parametrize("model", MODELS)
def test_z0_f_thickness_correction_lowers_impedance(model):
    thin = quasi_static_z(model=model, t=None)
    thick = quasi_static_z(model=model, t=35e-6)
    # thickness adds to W, and a wider strip has lower Z -> Z(t) < Z(no t)
    assert np.all(thick < thin)


@pytest.mark.parametrize("model", MODELS)
def test_z0_f_quasi_static_depends_only_on_geometry_ratio(model):
    base = quasi_static_z(model=model, t=None, w=3e-3, h=1.6e-3)
    doubled = quasi_static_z(model=model, t=None, w=6e-3, h=3.2e-3)
    # 6/3.2 = 3/1.6 = 1.875 -> same static impedance
    np.testing.assert_allclose(doubled, base)


# LOOKS WRONG: defaults are w=3 and h=1.6 with both documented in m, I would expect 3e-3 and 1.6e-3, since these look like millimetre values.
# LOOKS WRONG: the Note says "QUCS mode is the default", but compatibility_mode is documented with default None and 'qucs' as an opt-in, so the two statements contradict each other.
# LOOKS WRONG: rho is given in "ohm / m", I would expect ohm * m, which is the unit of resistivity and matches the default 1.68e-8 for copper.
# LOOKS WRONG: Wheeler1942, "Formulas for the Skin Effect", is cited for the Wheeler impedance model, I would expect a Wheeler paper on strip-line impedance, since that title concerns conductor loss.
# LOOKS WRONG: the Kirschning reference gives Electronics Letters vol. 8 in 1982, I would expect vol. 18, which is the 1982 volume.

# NOT SETTLED: when z0_override is set, should Z0_f return the computed characteristic impedance or the overriding value?
# NOT SETTLED: Z0_f is called deprecated, so should reading it emit a deprecation warning, and of which category?
