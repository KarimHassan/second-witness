import numpy as np
import pytest

from skrf.frequency import Frequency
from skrf.media.coaxial import Coaxial

# Vacuum permittivity in F/m.
EPS0 = 8.8541878128e-12
NPOINTS = 5
# The docstring gives no formula for C. These tests use the electrostatic
# capacitance per unit length of concentric cylinders:
#   C = 2*pi*EPS0*Re(eps_r) / ln(Dout/Dint)
# with 2*pi*EPS0 = 55.6325 pF/m.
RTOL = 1e-6


def freq():
    return Frequency(1, 5, NPOINTS, unit="GHz")


def assert_c(media, expected, rtol=RTOL):
    actual = np.asarray(media.C) * np.ones(NPOINTS)
    np.testing.assert_allclose(actual, expected * np.ones(NPOINTS), rtol=rtol, atol=0)


def test_capacitance_default_geometry():
    # 55.6325 pF/m / ln(5/0.81) = 55.6325 / 1.820158 = 30.565 pF/m
    expected = 2 * np.pi * EPS0 / np.log(5 / 0.81)
    assert_c(Coaxial(freq()), expected)


def test_capacitance_rg58():
    # 55.6325 * 2.3 / ln(2.95/0.91) = 127.955 / 1.176116 = 108.79 pF/m
    expected = 2 * np.pi * EPS0 * 2.3 / np.log(2.95 / 0.91)
    media = Coaxial(freq(), Dint=0.91e-3, Dout=2.95e-3, epsilon_r=2.3,
                    tan_delta=2e-4, sigma=58e6, z0_port=50)
    assert_c(media, expected)


def test_capacitance_apc7_air_line():
    # 55.6325 / ln(7.00/3.04) = 55.6325 / 0.834053 = 66.70 pF/m
    expected = 2 * np.pi * EPS0 / np.log(7.00 / 3.04)
    assert_c(Coaxial(freq(), Dint=3.04e-3, Dout=7.00e-3), expected)


def test_capacitance_when_log_ratio_is_one():
    # ln(Dout/Dint) = ln(e) = 1, so C = 2*pi*EPS0 = 55.6325 pF/m
    expected = 2 * np.pi * EPS0
    assert_c(Coaxial(freq(), Dint=1e-3, Dout=np.e * 1e-3), expected)


@pytest.mark.parametrize("scale", [0.1, 10.0])
def test_capacitance_depends_only_on_diameter_ratio(scale):
    # ln(3.5*scale / (1*scale)) = ln(3.5) = 1.252763
    # 55.6325 * 2.1 / 1.252763 = 93.26 pF/m
    expected = 2 * np.pi * EPS0 * 2.1 / np.log(3.5)
    media = Coaxial(freq(), Dint=1e-3 * scale, Dout=3.5e-3 * scale, epsilon_r=2.1)
    assert_c(media, expected)


@pytest.mark.parametrize("tan_delta", [0, 1e-3, 0.1])
def test_capacitance_uses_real_permittivity_with_loss_tangent(tan_delta):
    # Re(2.1*(1 - j*tan_delta)) = 2.1, so C = 93.26 pF/m for every tan_delta
    expected = 2 * np.pi * EPS0 * 2.1 / np.log(3.5)
    media = Coaxial(freq(), Dint=1e-3, Dout=3.5e-3, epsilon_r=2.1,
                    tan_delta=tan_delta)
    assert_c(media, expected)


def test_capacitance_from_dielectric_dict():
    # Re(ep_r) = 2.1, so C = 55.6325 * 2.1 / ln(3.5) = 93.26 pF/m
    expected = 2 * np.pi * EPS0 * 2.1 / np.log(3.5)
    media = Coaxial(freq(), Dint=1e-3, Dout=3.5e-3,
                    dielectric={"ep_r": 2.1 * (1 - 0.01j)})
    assert_c(media, expected)


def test_capacitance_unaffected_by_dielectric_permeability():
    # mu_r is a magnetic property: C = 55.6325 * 2.1 / ln(3.5) = 93.26 pF/m
    expected = 2 * np.pi * EPS0 * 2.1 / np.log(3.5)
    media = Coaxial(freq(), Dint=1e-3, Dout=3.5e-3,
                    dielectric={"ep_r": 2.1, "mu_r": 4})
    assert_c(media, expected)


@pytest.mark.parametrize("kwargs", [
    {"sigma": 1e6},
    {"tout": 0.1e-3},
    {"model": "tesche"},
    {"inner_conductor": {"sigma": 58e6, "rms_roughness": 0.6e-6},
     "outer_conductor": {"sigma": 58e6, "rms_roughness": 1e-6}},
])
def test_capacitance_independent_of_conductor_description(kwargs):
    # Conductors do not change the filled geometry:
    # 55.6325 * 2.3 / ln(2.95/0.91) = 108.79 pF/m
    expected = 2 * np.pi * EPS0 * 2.3 / np.log(2.95 / 0.91)
    media = Coaxial(freq(), Dint=0.91e-3, Dout=2.95e-3, epsilon_r=2.3, **kwargs)
    assert_c(media, expected)


def test_capacitance_vector_permittivity():
    # eps_r = 1, 1.5, 2, 2.5, 3 with ln(3.5) = 1.252763
    # C = 44.41, 66.61, 88.82, 111.02, 133.22 pF/m
    eps_r = np.array([1.0, 1.5, 2.0, 2.5, 3.0])
    expected = 2 * np.pi * EPS0 * eps_r / np.log(3.5)
    media = Coaxial(freq(), Dint=1e-3, Dout=3.5e-3, epsilon_r=eps_r)
    assert_c(media, expected)


def test_capacitance_vector_diameters():
    # Dout/Dint = 2, 3, 4, 5, 6
    # C = 55.6325/ln(ratio) = 80.26, 50.64, 40.13, 34.57, 31.05 pF/m
    dint = np.full(NPOINTS, 1e-3)
    dout = np.array([2e-3, 3e-3, 4e-3, 5e-3, 6e-3])
    expected = 2 * np.pi * EPS0 / np.log(np.array([2.0, 3.0, 4.0, 5.0, 6.0]))
    assert_c(Coaxial(freq(), Dint=dint, Dout=dout), expected)
