import numpy as np
import pytest

from fluids.geometry import SA_torispheroidal

# Notation: f = f_d, k = f_k.
# alpha_1 is the depth of the spherical dish divided by D.
# For a full head, alpha = a/D is the total head depth divided by D, which is
#   f - sqrt(f^2 - 2*f*k + k - 0.25) = alpha_2,
# so asin((alpha - alpha_2)/k) = 0.
# S_1 is the spherical cap area 2*pi*(f*D)*(alpha_1*D), so it uses alpha_1.


def test_documented_example():
    # D = 2.54, f*D = 2.64, k*D = 0.1584
    # (0.5-k)/(f-k) = 1.1116/2.4816 = 0.447937; cosine = 0.894065
    # alpha_1*D = 2.64*(1-0.894065) = 0.279668
    # S1 = 2*pi*2.64*0.279668 = 4.63901
    # S2 = 2*pi*0.1584*(1.1116*1.106331 + 0.1584*0.894065) = 1.36491
    # S1 + S2 = 6.00393, in agreement with the documented value
    result = SA_torispheroidal(D=2.54, f=1.039370079, k=0.062362205)
    assert result == pytest.approx(6.00394283477063, rel=1e-9)


def test_thirty_degree_junction():
    # f = 0.9, k = 0.1: (0.5-k)/(f-k) = 0.4/0.8 = 0.5; cosine = sqrt(3)/2
    # alpha_1 = 0.9*(1 - sqrt(3)/2)
    # alpha - alpha_1 = 0.1*sqrt(3)/2; asin(sqrt(3)/2) = pi/3
    # S1 = 2*pi*0.9*alpha_1
    # S2 = 2*pi*0.1*(0.1*sqrt(3)/2 + 0.4*pi/3)
    s1 = 2*np.pi*0.9*0.9*(1 - np.sqrt(3)/2)
    s2 = 2*np.pi*0.1*(0.1*np.sqrt(3)/2 + 0.4*np.pi/3)
    assert SA_torispheroidal(D=1.0, f=0.9, k=0.1) == pytest.approx(s1 + s2, rel=1e-10)


def test_three_four_five_geometry():
    # f = 0.7, k = 0.2: (0.5-k)/(f-k) = 0.3/0.5 = 0.6; cosine = 0.8
    # alpha_1 = 0.7*(1-0.8) = 0.14
    # alpha = 0.7 - sqrt(0.49 - 0.28 + 0.2 - 0.25) = 0.7 - 0.4 = 0.3
    # S1 = 2*pi*0.7*0.14 = 2*pi*0.098
    # S2 = 2*pi*0.2*(0.16 + 0.3*asin(0.8)), asin(0.8) = 0.9272952180016122
    # D = 2, so multiply by 4
    expected = 4*2*np.pi*(0.098 + 0.2*(0.16 + 0.3*0.9272952180016122))
    assert SA_torispheroidal(D=2.0, f=0.7, k=0.2) == pytest.approx(expected, rel=1e-10)


def test_four_three_five_geometry():
    # f = 0.6, k = 0.1: (0.5-k)/(f-k) = 0.4/0.5 = 0.8; cosine = 0.6
    # alpha_1 = 0.6*(1-0.6) = 0.24
    # alpha = 0.6 - sqrt(0.36 - 0.12 + 0.1 - 0.25) = 0.6 - 0.3 = 0.3
    # S1 = 2*pi*0.6*0.24 = 2*pi*0.144
    # S2 = 2*pi*0.1*(0.06 + 0.4*asin(0.6)), asin(0.6) = 0.6435011087932844
    # D = 3, so multiply by 9
    expected = 9*2*np.pi*(0.144 + 0.1*(0.06 + 0.4*0.6435011087932844))
    assert SA_torispheroidal(D=3.0, f=0.6, k=0.1) == pytest.approx(expected, rel=1e-10)


@pytest.mark.parametrize("f, k", [(1.0, 0.06), (0.9, 0.17), (1.5, 0.1), (0.8, 0.2)])
def test_matches_numerical_surface_of_revolution(f, k):
    D = 1.7
    # Meridian angle theta is measured from the head axis.
    # The dish and knuckle are tangent at sin(theta0) = (0.5-k)/(f-k).
    theta0 = np.arcsin((0.5 - k)/(f - k))
    nodes, weights = np.polynomial.legendre.leggauss(40)

    def integrate(func, lo, hi):
        x = 0.5*(hi - lo)*nodes + 0.5*(hi + lo)
        return 0.5*(hi - lo)*np.sum(weights*func(x))

    # dish: radius from axis f*sin(t), arc element f*dt
    dish = integrate(lambda t: 2*np.pi*f*np.sin(t)*f, 0.0, theta0)
    # knuckle: radius from axis 0.5-k+k*sin(t), arc element k*dt
    knuckle = integrate(lambda t: 2*np.pi*(0.5 - k + k*np.sin(t))*k, theta0, np.pi/2)
    expected = D**2*(dish + knuckle)
    assert SA_torispheroidal(D=D, f=f, k=k) == pytest.approx(expected, rel=1e-10)


def test_area_scales_with_diameter_squared():
    # Both S1 and S2 are proportional to D^2, so 5x the diameter gives 25x the area
    small = SA_torispheroidal(D=0.5, f=1.0, k=0.06)
    large = SA_torispheroidal(D=2.5, f=1.0, k=0.06)
    assert large == pytest.approx(25*small, rel=1e-12)


# LOOKS WRONG: S_1 = 2*pi*D^2*f_d*alpha is stated, but I expect 2*pi*D^2*f_d*alpha_1, because the spherical cap depth is alpha_1 and using the full depth gives about 8.35 m^2 for the example instead of 6.0039 m^2.
# LOOKS WRONG: alpha = a/D_i is stated without defining a or saying how it relates to alpha_2, but I expect a to be defined as the full head depth (so alpha = alpha_2 for a full head), because S_1 and S_2 cannot otherwise be evaluated from D, f and k.
