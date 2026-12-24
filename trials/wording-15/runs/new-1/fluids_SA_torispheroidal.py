import numpy as np
import pytest

from fluids.geometry import SA_torispheroidal


def area_by_quadrature(D, f, k):
    # Surface of revolution, SA = 2*pi * integral of r ds, in units of D.
    # Crown: r = f*sin(phi), ds = f dphi, for phi from 0 to theta.
    # Knuckle: r = (0.5 - k) + k*sin(phi), ds = k dphi, for phi from theta to pi/2.
    # sin(theta) = (0.5 - k)/(f - k), where the two arcs are tangent.
    theta = np.arcsin((0.5 - k) / (f - k))
    x, w = np.polynomial.legendre.leggauss(40)

    def integrate(func, a, b):
        return 0.5 * (b - a) * np.sum(w * func(0.5 * (b - a) * x + 0.5 * (a + b)))

    crown = integrate(lambda p: f * np.sin(p) * f, 0.0, theta)
    knuckle = integrate(lambda p: ((0.5 - k) + k * np.sin(p)) * k, theta, np.pi / 2)
    return 2 * np.pi * D**2 * (crown + knuckle)


def test_documented_example():
    # Value printed in the docstring. Hand check:
    # alpha1 = 0.110106, alpha2 = 0.165862
    # crown = f*alpha1 = 0.114441, knuckle = 0.033671
    # 2*pi*2.54**2*(0.114441 + 0.033671) = 6.0039
    result = SA_torispheroidal(D=2.54, f=1.039370079, k=0.062362205)
    assert result == pytest.approx(6.00394283477063, rel=1e-9)


def test_thirty_degree_crown():
    # f=0.9, k=0.1: sin(theta) = 0.4/0.8 = 0.5
    # alpha1 = 0.9*(1 - sqrt(3)/2) = 0.1205771
    # alpha2 = 0.9 - 0.8*sqrt(3)/2 = 0.2071797
    # alpha2 - alpha1 = 0.1*sqrt(3)/2; asin((alpha1 - alpha2)/k) = -pi/3
    # SA/D^2 = 2*pi*(0.9*alpha1 + 0.1*(alpha2 - alpha1 + 0.4*pi/3)) = 0.999451
    alpha1 = 0.9 * (1 - np.sqrt(3) / 2)
    expected = 2 * np.pi * (0.9 * alpha1 + 0.1 * (0.1 * np.sqrt(3) / 2 + 0.4 * np.pi / 3))
    assert SA_torispheroidal(D=1.0, f=0.9, k=0.1) == pytest.approx(expected, rel=1e-10)


def test_three_four_five_geometry():
    # f=0.7, k=0.2: sin(theta) = 0.3/0.5 = 0.6, cos(theta) = 0.8
    # alpha1 = 0.7*(1 - 0.8) = 0.14
    # alpha2 = 0.7 - 0.5*0.8 = 0.30
    # asin((0.14 - 0.30)/0.2) = -asin(0.8)
    # SA = 2*pi*2^2*(0.7*0.14 + 0.2*(0.16 + 0.3*asin(0.8))) = 4*1.166396
    expected = 2 * np.pi * 4.0 * (0.7 * 0.14 + 0.2 * (0.16 + 0.3 * np.arcsin(0.8)))
    assert SA_torispheroidal(D=2.0, f=0.7, k=0.2) == pytest.approx(expected, rel=1e-10)


@pytest.mark.parametrize("k", [0.0625, 0.125, 0.25])
def test_hemisphere_limit(k):
    # f=0.5: alpha1 = alpha2 = 0.5, so the knuckle term vanishes
    # SA = 2*pi*D^2*0.5*0.5 = pi*D^2/2
    D = 3.0
    assert SA_torispheroidal(D=D, f=0.5, k=k) == pytest.approx(np.pi * D**2 / 2, rel=1e-10)


def test_vanishing_knuckle_is_spherical_cap():
    # k -> 0, f=1: alpha1 = 1 - sqrt(0.75) = 0.1339746
    # SA = 2*pi*1*0.1339746 = 0.841787 (knuckle contributes O(k))
    expected = 2 * np.pi * (1 - np.sqrt(0.75))
    assert SA_torispheroidal(D=1.0, f=1.0, k=1e-8) == pytest.approx(expected, rel=1e-6)


@pytest.mark.parametrize("D, f, k", [
    (1.0, 1.0, 0.06),
    (2.5, 0.9, 0.17),
    (0.3, 0.8, 0.154),
    (4.0, 1.5, 0.1),
])
def test_matches_surface_of_revolution_integral(D, f, k):
    # Expected value is the direct integral of the two tangent arcs (see helper).
    expected = area_by_quadrature(D, f, k)
    assert SA_torispheroidal(D=D, f=f, k=k) == pytest.approx(expected, rel=1e-10)


def test_scales_with_diameter_squared():
    # f and k are dimensionless, so SA(3D)/SA(D) = 3^2 = 9
    small = SA_torispheroidal(D=1.0, f=1.0, k=0.06)
    large = SA_torispheroidal(D=3.0, f=1.0, k=0.06)
    assert large == pytest.approx(9 * small, rel=1e-12)


# LOOKS WRONG: S_1 = 2*pi*D^2*f_d*alpha with alpha = a/D_i, expected S_1 = 2*pi*D^2*f_d*alpha_1 and alpha = alpha_2 in S_2 for a full head, because the crown ends at depth alpha_1 and using the full depth for S_1 counts too much area.

# WORDING: the equations use f_d and f_k while the parameters are named f and k, so the docstring should state that f_d = f and f_k = k.
