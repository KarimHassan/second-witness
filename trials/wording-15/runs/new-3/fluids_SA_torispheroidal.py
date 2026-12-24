import numpy as np
import pytest

from fluids.geometry import SA_torispheroidal

# Full head: the liquid depth alpha equals the total head depth alpha_2, and the
# spherical dish ends at alpha_1. Therefore
#   S1 = 2*pi*D^2*f*alpha_1
#   S2 = 2*pi*D^2*k*(alpha_2 - alpha_1 + (0.5-k)*(asin(0) - asin((alpha_1-alpha_2)/k)))
# This reading of S1 reproduces the documented example and the surface of revolution.


def area_by_revolution(D, f, k):
    """Integrate 2*pi*x ds along the dish arc and then the knuckle arc."""
    theta = np.arcsin((0.5 - k) / (f - k))  # angle where the two arcs are tangent
    nodes, weights = np.polynomial.legendre.leggauss(60)

    def integrate(func, a, b):
        phi = 0.5 * (b - a) * nodes + 0.5 * (a + b)
        return 0.5 * (b - a) * np.sum(weights * func(phi))

    R, r = f * D, k * D
    dish = integrate(lambda p: 2 * np.pi * R * np.sin(p) * R, 0.0, theta)
    knuckle = integrate(
        lambda p: 2 * np.pi * ((0.5 - k) * D + r * np.sin(p)) * r, theta, np.pi / 2
    )
    return dish + knuckle


def test_documented_example():
    # Hand check: alpha_1 = 0.110106, alpha_2 = 0.165862
    # S1 = 40.5367*1.039370*0.110106 = 4.6391
    # S2 = 40.5367*0.062362*(0.055756 + 0.437638*1.10634) = 1.3649
    # S1 + S2 = 6.004
    result = SA_torispheroidal(D=2.54, f=1.039370079, k=0.062362205)
    assert result == pytest.approx(6.00394283477063, rel=1e-10)


@pytest.mark.parametrize("D", [1.0, 3.0])
def test_thirty_degree_tangent_closed_form(D):
    # f=0.75, k=0.25: sin(theta) = 0.25/0.5, so theta = 30 degrees
    # alpha_1 = 3/4*(1 - sqrt(3)/2); alpha_2 = 3/4 - sqrt(3)/4
    # S1/(2 pi D^2) = 9/16*(1 - sqrt(3)/2) = 9/16 - 9*sqrt(3)/32
    # S2/(2 pi D^2) = 1/4*(sqrt(3)/8 + 1/4*pi/3) = sqrt(3)/32 + pi/48
    # SA = 2 pi D^2*(9/16 - sqrt(3)/4 + pi/48), about 1.22483*D^2
    expected = 2 * np.pi * D**2 * (9 / 16 - np.sqrt(3) / 4 + np.pi / 48)
    assert SA_torispheroidal(D, 0.75, 0.25) == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("k", [0.125, 0.25])
def test_hemispherical_limit(k):
    # f=0.5: alpha_1 = alpha_2 = 0.5, so S2 = 0
    # S1 = 2 pi D^2*0.5*0.5 = pi D^2/2, with D=2 this is 2 pi
    assert SA_torispheroidal(2.0, 0.5, k) == pytest.approx(2 * np.pi, rel=1e-12)


@pytest.mark.parametrize(
    "D, f, k",
    [
        (1.0, 1.0, 0.06),
        (2.0, 1.0, 0.1),
        (0.5, 0.8, 0.154),
        (4.0, 0.9, 0.17),
        (10.0, 1.5, 0.08),
        (2.54, 1.039370079, 0.062362205),
    ],
)
def test_matches_surface_of_revolution(D, f, k):
    # Expected value: dish integral + knuckle integral (Gauss-Legendre quadrature)
    expected = area_by_revolution(D, f, k)
    assert SA_torispheroidal(D, f, k) == pytest.approx(expected, rel=1e-10)


def test_scales_with_diameter_squared():
    # f and k are dimensionless, so SA(3D)/SA(D) = 3^2 = 9
    small = SA_torispheroidal(1.2, 1.0, 0.06)
    large = SA_torispheroidal(3.6, 1.0, 0.06)
    assert large == pytest.approx(9 * small, rel=1e-12)


def test_area_between_flat_disk_and_hemisphere():
    # D=2: flat disk = pi*2^2/4 = pi; hemisphere = pi*2^2/2 = 2 pi
    result = SA_torispheroidal(2.0, 1.0, 0.1)
    assert np.pi < result < 2 * np.pi


# LOOKS WRONG: S1 = 2*pi*D^2*f_d*alpha is stated, but the full head needs S1 = 2*pi*D^2*f_d*alpha_1 (with alpha = alpha_2 in S2), because the spherical dish ends at alpha_1 and using the total depth gives about 8.35 m^2 instead of 6.00 m^2 for the documented example.
