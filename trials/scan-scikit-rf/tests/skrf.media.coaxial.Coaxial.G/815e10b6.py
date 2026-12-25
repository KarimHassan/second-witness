import numpy as np
import pytest

from skrf.frequency import Frequency
from skrf.media.coaxial import Coaxial

# vacuum permittivity, F/m (CODATA)
EPS0 = 8.8541878128e-12


def make_freq():
    # 1, 2, 3, 4, 5 GHz
    return Frequency(1, 5, 5, unit="GHz")


F = np.array([1e9, 2e9, 3e9, 4e9, 5e9])


def expected_g(eps_r, tan_delta, d_in, d_out, f=F):
    # G = omega * C * tan_delta
    # omega = 2*pi*f
    # C = 2*pi*EPS0*eps_r / ln(Dout/Dint)
    return 2 * np.pi * f * 2 * np.pi * EPS0 * eps_r * tan_delta / np.log(d_out / d_in)


def test_g_hand_computed_rg58_at_1ghz():
    line = Coaxial(make_freq(), Dint=0.91e-3, Dout=2.95e-3, epsilon_r=2.3, tan_delta=2e-4)
    g = np.broadcast_to(line.G, F.shape)
    # ln(2.95/0.91) = 1.176116
    # 4*pi^2*EPS0 = 3.495493e-10
    # G = 3.495493e-10 * 1e9 * 2.3 * 2e-4 / 1.176116 = 1.36715e-4 S/m
    assert g[0] == pytest.approx(1.36715e-4, rel=1e-4)


def test_g_is_proportional_to_frequency():
    line = Coaxial(make_freq(), Dint=0.91e-3, Dout=2.95e-3, epsilon_r=2.3, tan_delta=2e-4)
    # G(f) = 1.36715e-4 S/m * f / 1 GHz
    expected = 1.36715e-4 * np.array([1, 2, 3, 4, 5])
    np.testing.assert_allclose(line.G, expected, rtol=1e-4)


@pytest.mark.parametrize(
    "d_in, d_out, eps_r, tan_delta",
    [
        (0.81e-3, 5e-3, 1.0, 1e-3),
        (3.04e-3, 7.00e-3, 2.1, 4e-4),
        (1e-3, 10e-3, 10.0, 0.1),
        (1e-3, 2e-3, 4.0, 1.5),
    ],
)
def test_g_for_various_geometries_and_materials(d_in, d_out, eps_r, tan_delta):
    line = Coaxial(make_freq(), Dint=d_in, Dout=d_out, epsilon_r=eps_r, tan_delta=tan_delta)
    # 2*pi*f * 2*pi*EPS0*eps_r*tan_delta / ln(d_out/d_in)
    np.testing.assert_allclose(line.G, expected_g(eps_r, tan_delta, d_in, d_out), rtol=1e-6)


def test_g_is_zero_for_default_lossless_dielectric():
    line = Coaxial(make_freq())
    # tan_delta defaults to 0, so G = omega*C*0 = 0
    np.testing.assert_allclose(line.G, 0, atol=1e-15)


def test_g_with_default_diameters_and_permittivity():
    line = Coaxial(make_freq(), tan_delta=0.01)
    # defaults: eps_r = 1, Dint = 0.81 mm, Dout = 5 mm
    # 2*pi*f * 2*pi*EPS0*1*0.01 / ln(5/0.81)
    np.testing.assert_allclose(line.G, expected_g(1, 0.01, 0.81e-3, 5e-3), rtol=1e-6)


def test_g_does_not_depend_on_conductors():
    line = Coaxial(
        make_freq(), Dint=1e-3, Dout=3e-3, epsilon_r=2.0, tan_delta=1e-3,
        tout=0.1e-3,
        inner_conductor={"sigma": 1e6, "rms_roughness": 1e-6},
        outer_conductor={"sigma": 2e6, "rms_roughness": 2e-6},
    )
    # G is a property of the filling only:
    # 2*pi*f * 2*pi*EPS0*2*1e-3 / ln(3)
    np.testing.assert_allclose(line.G, expected_g(2.0, 1e-3, 1e-3, 3e-3), rtol=1e-6)


def test_g_with_tesche_model():
    line = Coaxial(
        make_freq(), Dint=1e-3, Dout=3e-3, epsilon_r=2.0, tan_delta=1e-3, model="tesche"
    )
    # 2*pi*f * 2*pi*EPS0*2*1e-3 / ln(3)
    np.testing.assert_allclose(line.G, expected_g(2.0, 1e-3, 1e-3, 3e-3), rtol=1e-6)


def test_g_from_dielectric_dict():
    line = Coaxial(
        make_freq(), Dint=1e-3, Dout=3e-3, dielectric={"ep_r": 2.5 * (1 - 0.02j)}
    )
    # ep_r = eps_r*(1 - j*tan_delta), so eps_r = 2.5, tan_delta = 0.02
    # 2*pi*f * 2*pi*EPS0*2.5*0.02 / ln(3)
    np.testing.assert_allclose(line.G, expected_g(2.5, 0.02, 1e-3, 3e-3), rtol=1e-6)


def test_g_from_dielectric_dict_is_independent_of_real_mu_r():
    line = Coaxial(
        make_freq(), Dint=1e-3, Dout=3e-3,
        dielectric={"ep_r": 2.5 * (1 - 0.02j), "mu_r": 4.0},
    )
    # permeability enters L, not the shunt conductance
    # 2*pi*f * 2*pi*EPS0*2.5*0.02 / ln(3)
    np.testing.assert_allclose(line.G, expected_g(2.5, 0.02, 1e-3, 3e-3), rtol=1e-6)


def test_g_from_empty_dielectric_dict_is_zero():
    line = Coaxial(make_freq(), dielectric={})
    # ep_r defaults to 1 (no imaginary part), so G = 0
    np.testing.assert_allclose(line.G, 0, atol=1e-15)


def test_g_with_frequency_dependent_material():
    eps_r = np.array([2.5, 2.4, 2.3, 2.2, 2.1])
    tan_delta = np.array([1e-4, 2e-4, 3e-4, 4e-4, 5e-4])
    line = Coaxial(make_freq(), Dint=1e-3, Dout=3e-3, epsilon_r=eps_r, tan_delta=tan_delta)
    # element by element: 2*pi*f[i] * 2*pi*EPS0*eps_r[i]*tan_delta[i] / ln(3)
    np.testing.assert_allclose(line.G, expected_g(eps_r, tan_delta, 1e-3, 3e-3), rtol=1e-6)
