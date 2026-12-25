import numpy as np
import pytest

from skrf.frequency import Frequency
from skrf.media.rectangularWaveguide import RectangularWaveguide

# Derivation used throughout:
#   lambda_c = v / f_c,  v = 1/sqrt(ep*mu),  f_c = v*kc/(2*pi)
#   kc = sqrt((m*pi/a)**2 + (n*pi/b)**2)
#   => lambda_c = 2*pi/kc = 2 / sqrt((m/a)**2 + (n/b)**2)

A = 22.86e-3  # m
B = 10.16e-3  # m


def _freq():
    return Frequency(8, 12, 5, unit="GHz")


def _guide(**kwargs):
    params = dict(a=A, b=B)
    params.update(kwargs)
    return RectangularWaveguide(_freq(), **params)


def _check(actual, expected):
    actual = np.asarray(actual)
    np.testing.assert_allclose(actual, expected * np.ones_like(actual, dtype=float), rtol=1e-9)


def test_te10_is_twice_the_width():
    # 2*a = 2*0.02286 = 0.04572 m
    _check(_guide().lambda_cutoff, 0.04572)


def test_te20_equals_the_width():
    # 2/(2/a) = a = 0.02286 m
    _check(_guide(m=2, n=0).lambda_cutoff, 0.02286)


def test_te01_is_twice_the_height():
    # 2*b = 2*0.01016 = 0.02032 m
    _check(_guide(m=0, n=1).lambda_cutoff, 0.02032)


@pytest.mark.parametrize("mode_type", ["te", "tm"])
def test_mode_11(mode_type):
    # 2*a*b/sqrt(a**2 + b**2), in cm: 4.645152/sqrt(6.258052) = 1.85687 cm
    expected = 2 * A * B / np.sqrt(A**2 + B**2)
    _check(_guide(mode_type=mode_type, m=1, n=1).lambda_cutoff, expected)


def test_higher_order_mode_32():
    # 2/sqrt((3/0.02286)**2 + (2/0.01016)**2)
    expected = 2 / np.sqrt((3 / 0.02286) ** 2 + (2 / 0.01016) ** 2)
    _check(_guide(m=3, n=2).lambda_cutoff, expected)


def test_default_height_is_half_the_width():
    # b = a/2 = 0.01 m, TE01: 2*b = 0.02 m
    guide = RectangularWaveguide(_freq(), a=0.02, m=0, n=1)
    _check(guide.lambda_cutoff, 0.02)


def test_default_width_is_one_metre():
    # a = 1 m, TE10: 2*a = 2 m
    guide = RectangularWaveguide(_freq())
    _check(guide.lambda_cutoff, 2.0)


@pytest.mark.parametrize("ep_r, mu_r", [(1, 1), (2.1, 1), (1, 3.0), (9.8, 1.5)])
def test_lossless_filling_does_not_change_cutoff_wavelength(ep_r, mu_r):
    # v and f_c both scale as 1/sqrt(ep_r*mu_r), so lambda_c = 2*a = 0.04572 m
    _check(_guide(ep_r=ep_r, mu_r=mu_r).lambda_cutoff, 0.04572)


def test_filling_given_as_dielectric_dict():
    # lossless filling cancels in v/f_c: 2*a = 0.04572 m
    guide = _guide(dielectric={"ep_r": 2.2, "mu_r": 1.0})
    _check(guide.lambda_cutoff, 0.04572)


def test_array_filling():
    # each frequency point: 2*a = 0.04572 m
    ep_r = np.linspace(2.0, 3.0, 5)
    _check(_guide(ep_r=ep_r).lambda_cutoff, 0.04572)


@pytest.mark.parametrize("rho", [None, 0, 1 / 58e6, 1e-6])
def test_wall_resistivity_does_not_change_cutoff_wavelength(rho):
    # lambda_c = v/f_c depends on geometry, mode and filling only: 2*a = 0.04572 m
    _check(_guide(rho=rho).lambda_cutoff, 0.04572)


def test_matches_documented_definition():
    guide = _guide(ep_r=2.5, mu_r=1.2, m=2, n=1)
    # documented: lambda_c = v/f_c with v = 1/sqrt(ep*mu)
    expected = 1 / np.sqrt(guide.ep * guide.mu) / guide.f_cutoff
    np.testing.assert_allclose(guide.lambda_cutoff, expected, rtol=1e-9)


# NOT SETTLED: lambda_c = v/f_c for a lossy filling (complex ep or mu), and whether f_c uses the complex values or their real parts; should lambda_cutoff be real or complex then?
