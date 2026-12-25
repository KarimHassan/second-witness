import numpy as np
import pytest

from skrf.frequency import Frequency
from skrf.media.rectangularWaveguide import RectangularWaveguide

C = 299792458.0  # speed of light in vacuum, m/s, equal to 1/sqrt(eps0*mu0)
RTOL = 1e-8


def make(npoints=3, **kw):
    freq = Frequency(75, 110, npoints, unit="GHz")
    return RectangularWaveguide(freq, **kw)


def check(wg, expected):
    np.testing.assert_allclose(wg.f_cutoff, expected, rtol=RTOL)


def test_default_width_te10():
    # a = 1 m: c/(2*1) = 149896229 Hz
    check(make(), 149896229.0)


def test_wr10_te10():
    # a = 100 mil = 2.54 mm: c/(2*0.00254) = c/0.00508, about 59.01 GHz
    check(make(a=2.54e-3), C / 0.00508)


def test_te20():
    # (c/2)*(2/0.02) = c*50 = 14989622900 Hz
    check(make(a=0.02, m=2), 14989622900.0)


def test_te01_uses_default_height_of_half_width():
    # b = a/2 = 0.01: c/(2*0.01) = 14989622900 Hz
    check(make(a=0.02, m=0, n=1, model="marcuvitz"), 14989622900.0)


def test_te01_explicit_height():
    # c/(2*0.005) = 29979245800 Hz
    check(make(a=0.02, b=0.005, m=0, n=1, model="marcuvitz"), 29979245800.0)


def test_te10_independent_of_height():
    # n = 0, so b drops out: c/(2*0.02) = 7494811450 Hz
    check(make(a=0.02, b=0.003), 7494811450.0)
    check(make(a=0.02, b=0.015), 7494811450.0)


@pytest.mark.parametrize("mode_type", ["te", "tm"])
def test_mode_11(mode_type):
    # sqrt((1/0.04)^2 + (1/0.03)^2) = sqrt(625 + 1111.111...) = 41.666... = 1/0.024
    # f = c/(2*0.024) = c/0.048
    wg = make(a=0.04, b=0.03, m=1, n=1, mode_type=mode_type, model="marcuvitz")
    check(wg, C / 0.048)


def test_tm21():
    # m/a = 2/0.04 = 50, n/b = 1/0.015 = 66.666...
    # sqrt(50^2 + 66.666...^2) = 83.333...; f = (c/2)*(250/3) = c*125/3
    wg = make(a=0.04, b=0.015, m=2, n=1, mode_type="tm", model="marcuvitz")
    check(wg, C * 125 / 3)


def test_relative_permittivity():
    # v = c/sqrt(2.25) = c/1.5: f = c/(1.5*2*0.02) = c/0.06
    check(make(a=0.02, ep_r=2.25), C / 0.06)


def test_relative_permeability():
    # v = c/sqrt(4) = c/2: f = c/(2*2*0.02) = c/0.08
    check(make(a=0.02, mu_r=4), C / 0.08)


def test_permittivity_and_permeability_combined():
    # v = c/sqrt(2*8) = c/4: f = c/(4*2*0.02) = c/0.16
    check(make(a=0.02, ep_r=2, mu_r=8), C / 0.16)


def test_dielectric_dict_permittivity_only():
    # ep_r = 4, mu_r defaults to 1: f = c/(2*2*0.02) = c/0.08
    check(make(a=0.02, dielectric={"ep_r": 4}), C / 0.08)


def test_dielectric_dict_permeability_only():
    # mu_r = 9, ep_r defaults to 1: f = c/(3*2*0.02) = c/0.12
    check(make(a=0.02, dielectric={"mu_r": 9}), C / 0.12)


def test_frequency_dependent_permittivity():
    # c/(2*0.02*sqrt(ep_r)) for ep_r = 1, 4, 9: c/0.04, c/0.08, c/0.12
    wg = make(npoints=3, a=0.02, ep_r=np.array([1.0, 4.0, 9.0]))
    check(wg, np.array([C / 0.04, C / 0.08, C / 0.12]))


@pytest.mark.parametrize(
    "kw",
    [
        {"rho": None},
        {"rho": 0},
        {"rho": 1e-6, "roughness": 1e-6},
        {"model": "marcuvitz"},
        {"wall_a": {"sigma": 1e7}, "wall_b": {"sigma": 2e7}},
    ],
)
def test_wall_properties_do_not_enter_cutoff(kw):
    # The formula has no wall terms: c/(2*0.00254) = c/0.00508
    check(make(a=2.54e-3, **kw), C / 0.00508)


# NOT SETTLED: f_cutoff with a complex (lossy) ep_r or mu_r, where v = 1/sqrt(eps*mu) is complex: should it return the complex value, its real part, or a value computed from the real parts of the material constants?
