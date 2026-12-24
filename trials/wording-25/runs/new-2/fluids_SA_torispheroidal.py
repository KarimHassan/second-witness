import numpy as np
import pytest

from fluids.geometry import SA_torispheroidal

# Notation: f = f_d (dish radius / D), k = f_k (knuckle radius / D).
# The head is a spherical cap (radius f*D) joined tangentially to a toroidal
# knuckle (tube radius k*D) that ends tangent to the cylinder. Therefore the
# full-head depth alpha equals the knuckle-centre depth alpha_2.


def documented_area(D, f, k):
    alpha_1 = f * (1 - np.sqrt(1 - ((0.5 - k) / (f - k)) ** 2))
    alpha_2 = f - np.sqrt(f**2 - 2 * f * k + k - 0.25)
    alpha = alpha_2  # full head
    S_1 = 2 * np.pi * D**2 * f * alpha_1  # spherical cap: 2*pi*R*h
    S_2 = 2 * np.pi * D**2 * k * (
        alpha - alpha_1 + (0.5 - k) * (
            np.arcsin((alpha - alpha_2) / k) - np.arcsin((alpha_1 - alpha_2) / k)
        )
    )
    return S_1 + S_2


def integrated_area(D, f, k):
    """Surface of revolution of the meridian, by Gauss-Legendre quadrature."""
    nodes, weights = np.polynomial.legendre.leggauss(60)
    theta = np.arcsin((0.5 - k) / (f - k))  # dish/knuckle tangent angle

    def integrate(func, a, b):
        x = 0.5 * (b - a) * nodes + 0.5 * (a + b)
        return 0.5 * (b - a) * np.sum(weights * func(x))

    # Dish: radius from axis f*sin(phi), arc element f*dphi
    dish = integrate(lambda p: 2 * np.pi * f * np.sin(p) * f, 0.0, theta)
    # Knuckle: radius from axis (0.5-k) + k*sin(phi), arc element k*dphi
    knuckle = integrate(
        lambda p: 2 * np.pi * ((0.5 - k) + k * np.sin(p)) * k, theta, np.pi / 2
    )
    return D**2 * (dish + knuckle)


def test_documented_example():
    # D=2.54, f=1.039370079, k=0.062362205
    # alpha_1 ~ 0.110106, alpha_2 ~ 0.165861
    # S = 2*pi*2.54^2*(0.114441 + 0.033670) ~ 6.0039
    result = SA_torispheroidal(D=2.54, f=1.039370079, k=0.062362205)
    assert result == pytest.approx(6.00394283477063, rel=1e-9)


def test_thirty_degree_junction():
    # f=0.9, k=0.1: sin(theta) = 0.4/0.8 = 0.5, theta = pi/6
    # dish    = f^2*(1 - cos(theta)) = 0.81*(1 - sqrt(3)/2) = 0.1085194
    # knuckle = k*((0.5-k)*(pi/2 - theta) + k*cos(theta))
    #         = 0.1*(0.4*pi/3 + 0.1*sqrt(3)/2)             = 0.0505482
    # SA      = 2*pi*(0.1085194 + 0.0505482)               ~ 0.999451
    expected = 2 * np.pi * (
        0.81 * (1 - np.sqrt(3) / 2) + 0.1 * (0.4 * np.pi / 3 + 0.1 * np.sqrt(3) / 2)
    )
    assert SA_torispheroidal(D=1.0, f=0.9, k=0.1) == pytest.approx(expected, rel=1e-10)


def test_asme_flanged_and_dished():
    # f=1, k=0.06: sin(theta) = 0.44/0.94
    # dish    = 1 - cos(theta)                               ~ 0.116317
    # knuckle = 0.06*(0.44*(pi/2 - theta) + 0.06*cos(theta)) ~ 0.031791
    # SA      = 2*pi*3^2*(0.116317 + 0.031791)               ~ 8.3753
    s = 0.44 / 0.94
    c = np.sqrt(1 - s**2)
    expected = 2 * np.pi * 9.0 * (
        (1 - c) + 0.06 * (0.44 * (np.pi / 2 - np.arcsin(s)) + 0.06 * c)
    )
    assert SA_torispheroidal(D=3.0, f=1.0, k=0.06) == pytest.approx(expected, rel=1e-10)


@pytest.mark.parametrize(
    "D, f, k",
    [
        (1.0, 1.0, 0.06),
        (2.0, 0.9, 0.17),
        (0.5, 0.8, 0.154),
        (4.0, 1.5, 0.1),
        (10.0, 1.0, 0.1),
        (1.7, 0.7, 0.2),
    ],
)
def test_matches_documented_equation(D, f, k):
    # S_1 + S_2 evaluated as in documented_area, with alpha_1 in S_1
    assert SA_torispheroidal(D, f, k) == pytest.approx(documented_area(D, f, k), rel=1e-10)


@pytest.mark.parametrize(
    "D, f, k",
    [
        (1.0, 1.0, 0.06),
        (2.54, 1.039370079, 0.062362205),
        (3.0, 0.8, 0.154),
        (5.0, 2.0, 0.03),
        (1.0, 0.6, 0.3),
    ],
)
def test_matches_surface_of_revolution(D, f, k):
    # Independent check: integral of 2*pi*r ds over dish and knuckle
    assert SA_torispheroidal(D, f, k) == pytest.approx(integrated_area(D, f, k), rel=1e-9)


@pytest.mark.parametrize("D", [0.01, 0.5, 7.0, 100.0])
def test_scales_with_diameter_squared(D):
    # f and k are dimensionless, so SA(D) = D^2 * SA(1)
    unit = SA_torispheroidal(1.0, 1.0, 0.06)
    assert SA_torispheroidal(D, 1.0, 0.06) == pytest.approx(D**2 * unit, rel=1e-12)


@pytest.mark.parametrize("f, k", [(1.0, 0.06), (0.9, 0.17), (0.8, 0.154)])
def test_between_flat_disc_and_hemisphere(f, k):
    # flat disc pi/4 ~ 0.785 < dished head < hemisphere pi/2 ~ 1.571 (D=1)
    result = SA_torispheroidal(1.0, f, k)
    assert np.pi / 4 < result < np.pi / 2


# LOOKS WRONG: S_1 = 2*pi*D^2*f_d*alpha is stated, but S_1 = 2*pi*D^2*f_d*alpha_1 is expected, because the spherical cap ends at depth alpha_1 and only alpha_1 is consistent with S_2 and the example.
# LOOKS WRONG: alpha = a/D_i is stated with a and D_i never defined, but a should be identified as the head depth (so alpha = alpha_2 for a full head) and D_i as D, because the result depends on it.
