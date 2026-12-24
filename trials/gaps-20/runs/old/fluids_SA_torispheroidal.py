import numpy as np
import pytest

from fluids.geometry import SA_torispheroidal

# Geometry used below, all lengths divided by D:
#   alpha1 = axial depth where the dish meets the knuckle
#   alpha2 = axial position of the knuckle centre, which is where the knuckle
#            becomes tangent to the cylinder, so alpha = alpha2 for a full head
#   S1 = 2*pi*D^2*f*alpha1 (spherical cap of radius f*D and height alpha1*D)


def area_from_equation(D, f, k):
    alpha1 = f*(1 - np.sqrt(1 - ((0.5 - k)/(f - k))**2))
    alpha2 = f - np.sqrt(f**2 - 2*f*k + k - 0.25)
    alpha = alpha2
    S1 = 2*np.pi*D**2*f*alpha1
    S2 = 2*np.pi*D**2*k*(alpha - alpha1 + (0.5 - k)*(
        np.arcsin((alpha - alpha2)/k) - np.arcsin((alpha1 - alpha2)/k)))
    return S1 + S2


def area_from_revolution(D, f, k):
    # Dish: polar angle 0..t0, radius f, distance from axis f*sin(t).
    # Knuckle: angle t0..pi/2, radius k, distance from axis 0.5-k+k*sin(t).
    # Area = integral of 2*pi*(distance from axis) ds, times D^2.
    t0 = np.arcsin((0.5 - k)/(f - k))
    x, w = np.polynomial.legendre.leggauss(60)

    def integrate(func, a, b):
        return 0.5*(b - a)*np.sum(w*func(0.5*(b - a)*x + 0.5*(a + b)))

    dish = integrate(lambda t: 2*np.pi*f*np.sin(t)*f, 0.0, t0)
    knuckle = integrate(lambda t: 2*np.pi*(0.5 - k + k*np.sin(t))*k,
                        t0, np.pi/2)
    return D**2*(dish + knuckle)


def test_documented_example():
    # D=2.54, f=1.039370079, k=0.062362205
    # alpha1 ~ 0.110106, alpha2 ~ 0.165862
    # S1 ~ 4.6390, S2 ~ 1.3649, total ~ 6.0040
    result = SA_torispheroidal(D=2.54, f=1.039370079, k=0.062362205)
    assert result == pytest.approx(6.00394283477063, rel=1e-9)


def test_hand_reduced_case_f1_k01():
    # alpha1 = 1 - sqrt(1 - (4/9)^2) = 1 - sqrt(65)/9
    # alpha2 = 1 - sqrt(1 - 0.2 + 0.1 - 0.25) = 1 - sqrt(0.65)
    # alpha2 - alpha1 = sqrt(0.65)/9
    # (alpha1 - alpha2)/k = -sqrt(65)/9
    # SA = 2*pi*(alpha1 + 0.1*(sqrt(0.65)/9 + 0.4*asin(sqrt(65)/9))) ~ 0.99
    expected = 2*np.pi*(1 - np.sqrt(65)/9
                        + 0.1*(np.sqrt(0.65)/9
                               + 0.4*np.arcsin(np.sqrt(65)/9)))
    assert SA_torispheroidal(D=1.0, f=1.0, k=0.1) == pytest.approx(expected, rel=1e-10)


@pytest.mark.parametrize("D,f,k", [
    (1.0, 1.0, 0.06),
    (2.0, 0.9, 0.17),
    (0.3, 0.8, 0.154),
    (5.0, 1.5, 0.1),
    (10.0, 0.7, 0.3),
])
def test_matches_documented_equations(D, f, k):
    # expected = S1 + S2, evaluated term by term in area_from_equation
    expected = area_from_equation(D, f, k)
    assert SA_torispheroidal(D, f, k) == pytest.approx(expected, rel=1e-10)


@pytest.mark.parametrize("D,f,k", [
    (1.0, 1.0, 0.06),
    (2.54, 1.039370079, 0.062362205),
    (3.0, 0.9, 0.17),
    (0.5, 2.0, 0.02),
])
def test_matches_surface_of_revolution(D, f, k):
    # expected = direct integration of the dish and knuckle arcs
    expected = area_from_revolution(D, f, k)
    assert SA_torispheroidal(D, f, k) == pytest.approx(expected, rel=1e-10)


@pytest.mark.parametrize("D", [0.01, 1.0, 7.5, 100.0])
def test_scales_with_diameter_squared(D):
    # f and k are dimensionless, so SA(D) = D^2 * SA(1)
    expected = D**2*area_from_equation(1.0, 1.0, 0.1)
    assert SA_torispheroidal(D, 1.0, 0.1) == pytest.approx(expected, rel=1e-10)


def test_dish_radius_half_gives_hemisphere():
    # f=0.5, k=0.25: alpha1 = 0.5, alpha2 = 0.5
    # S1 = 2*pi*4*0.5*0.5 = 2*pi, S2 = 0
    assert SA_torispheroidal(2.0, 0.5, 0.25) == pytest.approx(2*np.pi, rel=1e-10)


def test_knuckle_radius_half_gives_hemisphere():
    # f=1, k=0.5: alpha1 = 0, alpha2 = 1 - sqrt(0.25) = 0.5
    # S1 = 0, S2 = 2*pi*4*0.5*0.5 = 2*pi
    assert SA_torispheroidal(2.0, 1.0, 0.5) == pytest.approx(2*np.pi, rel=1e-10)


def test_small_knuckle_approaches_spherical_cap():
    # k -> 0: cap height/D = f - sqrt(f^2 - 0.25) = 1 - sqrt(0.75)
    # SA = 2*pi*1*(1 - sqrt(0.75)) ~ 0.841787
    expected = 2*np.pi*(1 - np.sqrt(0.75))
    assert SA_torispheroidal(1.0, 1.0, 1e-9) == pytest.approx(expected, rel=1e-6)

# NOT SETTLED: The documented S1 uses alpha, but geometry and the documented example require alpha1 (with alpha = alpha2 for a full head), which these tests assume; should the equation read S1 = 2*pi*D^2*f_d*alpha_1 and define alpha = alpha_2?
# NOT SETTLED: The notation a/D_i suggests an inside diameter, but D is only called the main cylinder diameter; should callers pass the inside diameter to get the inner surface area?
# NOT SETTLED: At k = 0 the arcsine arguments divide by zero; should the function return the spherical cap area 2*pi*D^2*f*(f - sqrt(f^2 - 0.25)), as I would expect, or raise an error?
# NOT SETTLED: At f = k = 0.5 (an exact hemisphere) alpha1 contains 0/0; should the function return pi*D^2/2, as I would expect, or raise an error?
