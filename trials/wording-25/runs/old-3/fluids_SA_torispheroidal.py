import numpy as np
import pytest

from fluids.geometry import SA_torispheroidal

# Full head: the fill depth alpha equals the head depth alpha_2.
# The spherical crown ends at alpha_1, so S_1 uses alpha_1, and S_2 uses alpha = alpha_2.


def test_documented_example():
    # f*D = 2.64, k*D = 0.1584
    # alpha_1 ~ 0.110106, alpha_2 ~ 0.165861
    # S_1 ~ 4.6391, S_2 ~ 1.3649, total ~ 6.0040
    result = SA_torispheroidal(D=2.54, f=1.039370079, k=0.062362205)
    assert result == pytest.approx(6.00394283477063, rel=1e-9)


@pytest.mark.parametrize("D", [0.3, 1.0, 4.0])
def test_3_4_5_geometry(D):
    # f=0.75, k=0.125: (0.5-k)/(f-k) = 0.375/0.625 = 0.6
    # alpha_1 = 0.75*(1-0.8) = 0.15
    # alpha_2 = 0.75 - sqrt(0.5625-0.1875+0.125-0.25) = 0.75-0.5 = 0.25
    # S_1 = 2*pi*D^2*0.75*0.15
    # S_2 = 2*pi*D^2*0.125*(0.25-0.15 + 0.375*(asin(0)-asin(-0.8)))
    expected = 2*np.pi*D**2*(0.75*0.15 + 0.125*(0.1 + 0.375*np.arcsin(0.8)))
    assert SA_torispheroidal(D, 0.75, 0.125) == pytest.approx(expected, rel=1e-10)


def test_30_degree_crown():
    # f=0.9, k=0.1: (0.5-k)/(f-k) = 0.4/0.8 = 0.5
    # alpha_1 = 0.9*(1-sqrt(3)/2)
    # alpha_2 = 0.9 - 0.8*sqrt(3)/2
    # alpha_2-alpha_1 = 0.1*sqrt(3)/2
    # asin(0)-asin(-sqrt(3)/2) = pi/3
    c = np.sqrt(3)/2
    D = 2.0
    S1 = 2*np.pi*D**2*0.9*(0.9*(1 - c))
    S2 = 2*np.pi*D**2*0.1*(0.1*c + 0.4*np.pi/3)
    assert SA_torispheroidal(D, 0.9, 0.1) == pytest.approx(S1 + S2, rel=1e-10)


def test_hemisphere_limit():
    # f=0.5: alpha_1 = alpha_2 = 0.5, so S_2 = 0
    # S_1 = 2*pi*D^2*0.5*0.5 = pi*D^2/2
    D = 3.0
    assert SA_torispheroidal(D, 0.5, 0.125) == pytest.approx(np.pi*D**2/2, rel=1e-10)


@pytest.mark.parametrize("f, k", [(1.0, 0.06), (0.9, 0.17), (0.8, 0.154), (1.5, 0.1)])
def test_matches_numerical_surface_of_revolution(f, k):
    # Independent check: area = integral of 2*pi*r ds over the two meridian arcs.
    # theta is measured from the axis, sin(theta_t) = (0.5-k)/(f-k).
    # Crown: r = f*D*sin(theta), ds = f*D*dtheta, 0..theta_t
    # Knuckle: r = D*(0.5-k + k*sin(theta)), ds = k*D*dtheta, theta_t..pi/2
    D = 1.7
    theta_t = np.arcsin((0.5 - k)/(f - k))
    x, w = np.polynomial.legendre.leggauss(40)

    def integrate(func, a, b):
        return 0.5*(b - a)*np.sum(w*func(0.5*(b - a)*x + 0.5*(a + b)))

    crown = integrate(lambda t: 2*np.pi*(f*D*np.sin(t))*f*D, 0.0, theta_t)
    knuckle = integrate(lambda t: 2*np.pi*D*(0.5 - k + k*np.sin(t))*k*D,
                        theta_t, np.pi/2)
    assert SA_torispheroidal(D, f, k) == pytest.approx(crown + knuckle, rel=1e-9)


def test_scales_with_diameter_squared():
    # f and k are dimensionless, so SA(5*D) = 25*SA(D)
    small = SA_torispheroidal(1.0, 1.0, 0.06)
    large = SA_torispheroidal(5.0, 1.0, 0.06)
    assert large == pytest.approx(25.0*small, rel=1e-12)


# LOOKS WRONG: S_1 = 2*pi*D^2*f_d*alpha with alpha = a/D_i, I would expect alpha_1 in S_1 for a full head (alpha = alpha_2 only in S_2), because the spherical crown ends at depth alpha_1 and using the full depth overstates the area and contradicts the example.
# LOOKS WRONG: alpha = a/D_i leaves "a" undefined although the function takes no fill height, I would expect alpha = alpha_2 (full head depth over diameter) to be stated, because the documented equations cannot otherwise be evaluated from D, f and k.
