import numpy as np
import pytest

from fluids.geometry import SA_torispheroidal


def expected_area(D, f, k):
    # Full head: S1 uses the dish depth alpha_1, and alpha = alpha_2 (total depth).
    a1 = f * (1 - np.sqrt(1 - ((0.5 - k) / (f - k)) ** 2))
    a2 = f - np.sqrt(f**2 - 2 * f * k + k - 0.25)
    S1 = 2 * np.pi * D**2 * f * a1
    S2 = 2 * np.pi * D**2 * k * (a2 - a1 + (0.5 - k) * np.arcsin((a2 - a1) / k))
    return S1 + S2


def area_by_integration(D, f, k):
    # Integrate dA = 2*pi*r*ds over the two circular arcs of the meridian.
    phi = np.arcsin((0.5 - k) / (f - k))  # angle from axis at the tangent point
    x, w = np.polynomial.legendre.leggauss(40)

    # Dish: r = f*D*sin(t), ds = f*D*dt, t from 0 to phi
    t = 0.5 * phi * (x + 1)
    dish = 0.5 * phi * np.sum(w * 2 * np.pi * f * D * np.sin(t) * f * D)

    # Knuckle: r = D*((0.5 - k) + k*sin(t)), ds = k*D*dt, t from phi to pi/2
    half = 0.5 * (np.pi / 2 - phi)
    t = phi + half * (x + 1)
    knuckle = half * np.sum(w * 2 * np.pi * D * ((0.5 - k) + k * np.sin(t)) * k * D)
    return dish + knuckle


def test_documented_example():
    # sin(phi) = 0.437638/0.977008 = 0.447937, cos(phi) = 0.894065
    # alpha_1 = 1.039370*(1 - 0.894065) = 0.110106
    # alpha_2 = 1.039370 - 0.977008*0.894065 = 0.165861
    # S1/D^2 = 2*pi*1.039370*0.110106 = 0.719054
    # S2/D^2 = 2*pi*0.062362*(0.055755 + 0.437638*1.106312) = 0.211560
    # SA = 2.54^2*(0.719054 + 0.211560) = 6.00395
    result = SA_torispheroidal(D=2.54, f=1.039370079, k=0.062362205)
    assert result == pytest.approx(6.00394283477063, rel=1e-9)


def test_thirty_degree_dish_closed_form():
    # f = 0.9, k = 0.1: sin(phi) = 0.4/0.8 = 0.5, so phi = 30 deg
    # alpha_1 = 0.9*(1 - sqrt(3)/2) = 0.120577
    # alpha_2 - alpha_1 = 0.1*sqrt(3)/2 = 0.086603
    # S1 = 2*pi*0.9*0.120577 = 0.681848
    # S2 = 2*pi*0.1*(0.086603 + 0.4*pi/3) = 0.317603
    # SA = 0.999451
    c = np.sqrt(3) / 2
    expected = (2 * np.pi * 0.9 * 0.9 * (1 - c)
                + 2 * np.pi * 0.1 * (0.1 * c + 0.4 * np.pi / 3))
    assert SA_torispheroidal(D=1.0, f=0.9, k=0.1) == pytest.approx(expected, rel=1e-10)


def test_asme_flanged_and_dished():
    # f = 1, k = 0.06: sin(phi) = 0.44/0.94 = 0.468085, cos(phi) = 0.883683
    # alpha_1 = 1 - 0.883683 = 0.116317
    # S1 = 2*pi*0.116317 = 0.730841
    # S2 = 2*pi*0.06*(0.06*0.883683 + 0.44*(pi/2 - 0.48714)) = 0.19974
    # SA = D^2*0.93058 = 4*0.93058 = 3.7223
    result = SA_torispheroidal(D=2.0, f=1.0, k=0.06)
    assert result == pytest.approx(expected_area(2.0, 1.0, 0.06), rel=1e-10)


def test_hemispherical_limit():
    # f = 0.5: alpha_1 = alpha_2 = 0.5, so S2 = 0 and
    # SA = 2*pi*D^2*0.5*0.5 = pi*D^2/2 = pi*9/2 = 14.137167
    result = SA_torispheroidal(D=3.0, f=0.5, k=0.25)
    assert result == pytest.approx(np.pi * 9.0 / 2, rel=1e-10)


@pytest.mark.parametrize("D, f, k", [
    (1.0, 1.0, 0.06),
    (2.0, 0.9, 0.17),
    (0.5, 0.8, 0.154),
    (4.0, 1.5, 0.1),
    (10.0, 2.0, 0.03),
])
def test_matches_surface_of_revolution(D, f, k):
    # Expected: 2*pi * integral of r ds over the dish and knuckle arcs
    result = SA_torispheroidal(D=D, f=f, k=k)
    assert result == pytest.approx(area_by_integration(D, f, k), rel=1e-9)


def test_area_scales_with_diameter_squared():
    # Both S1 and S2 are proportional to D^2, so tripling D gives 3^2 = 9 times the area
    small = SA_torispheroidal(D=1.0, f=1.0, k=0.06)
    large = SA_torispheroidal(D=3.0, f=1.0, k=0.06)
    assert large == pytest.approx(9 * small, rel=1e-12)


# LOOKS WRONG: S_1 = 2*pi*D^2*f_d*alpha is stated, I expect S_1 = 2*pi*D^2*f_d*alpha_1, because the dish is a spherical cap of depth alpha_1*D, and using the full head depth gives about 8.35 m^2 for the example instead of 6.004 m^2.
# LOOKS WRONG: alpha = a/D_i is stated with "a" never defined, I expect alpha = alpha_2 for a full head, because alpha is the liquid-depth variable of the partial-fill equations and the full head depth is alpha_2*D.
