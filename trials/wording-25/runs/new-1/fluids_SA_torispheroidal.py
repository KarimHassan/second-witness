import numpy as np
import pytest

from fluids.geometry import SA_torispheroidal

# Notation: f = f_d, k = f_k, a = head depth / D.
#   alpha_1 = f*(1 - sqrt(1 - ((0.5 - k)/(f - k))**2))
#   a = alpha_2 = f - sqrt(f**2 - 2*f*k + k - 0.25)
# The spherical crown has depth alpha_1*D and radius f*D, so its area is
# S_1 = 2*pi*D**2*f*alpha_1. The documented S_1 prints alpha instead of alpha_1.
# The cited example and the surface-of-revolution integral below check alpha_1.


def test_documented_example():
    # f = 1.039370079, k = 0.062362205
    # alpha_1 ~ 0.110106, a ~ 0.165861, asin((a - alpha_1)/k) ~ 1.10630
    # S/(2*pi*D**2) ~ 1.039370*0.110106
    #     + 0.062362*(0.055755 + 0.437638*1.10630) ~ 0.148112
    # 2*pi*2.54**2 ~ 40.537, so SA ~ 6.004 (using alpha in S_1 gives ~ 8.35)
    result = SA_torispheroidal(D=2.54, f=1.039370079, k=0.062362205)
    assert result == pytest.approx(6.00394283477063, rel=1e-9)


def test_thirty_degree_crown():
    # f = 0.9, k = 0.1: (0.5 - k)/(f - k) = 0.4/0.8 = 0.5
    # alpha_1 = 0.9*(1 - sqrt(3)/2)
    # a = 0.9 - 0.8*sqrt(3)/2
    # a - alpha_1 = 0.1*sqrt(3)/2, so asin((a - alpha_1)/k) = pi/3
    # SA = 2*pi*D**2*(0.9*alpha_1 + 0.1*(a - alpha_1 + 0.4*pi/3)), D = 1
    alpha_1 = 0.9*(1.0 - np.sqrt(3.0)/2.0)
    knuckle = 0.1*(0.1*np.sqrt(3.0)/2.0 + 0.4*np.pi/3.0)
    expected = 2.0*np.pi*(0.9*alpha_1 + knuckle)
    assert SA_torispheroidal(D=1.0, f=0.9, k=0.1) == pytest.approx(expected, rel=1e-9)


def test_three_four_five_geometry():
    # f = 0.7, k = 0.2: (0.5 - k)/(f - k) = 0.3/0.5 = 0.6, sqrt(1 - 0.36) = 0.8
    # alpha_1 = 0.7*(1 - 0.8) = 0.14
    # a = 0.7 - 0.5*0.8 = 0.3
    # asin((0.3 - 0.14)/0.2) = asin(0.8)
    # SA = 2*pi*2**2*(0.7*0.14 + 0.2*(0.16 + 0.3*asin(0.8)))
    expected = 2.0*np.pi*4.0*(0.7*0.14 + 0.2*(0.16 + 0.3*np.arcsin(0.8)))
    assert SA_torispheroidal(D=2.0, f=0.7, k=0.2) == pytest.approx(expected, rel=1e-9)


def test_dish_radius_equal_to_diameter():
    # f = 1, k = 0.1: (0.5 - k)/(f - k) = 4/9, sqrt(1 - 16/81) = sqrt(65)/9
    # alpha_1 = 1 - sqrt(65)/9
    # a = 1 - 0.9*sqrt(65)/9 = 1 - sqrt(65)/10
    # a - alpha_1 = sqrt(65)/90, (a - alpha_1)/k = sqrt(65)/9
    # SA = 2*pi*3**2*(alpha_1 + 0.1*(sqrt(65)/90 + 0.4*asin(sqrt(65)/9)))
    root = np.sqrt(65.0)
    expected = 2.0*np.pi*9.0*(
        1.0 - root/9.0 + 0.1*(root/90.0 + 0.4*np.arcsin(root/9.0)))
    assert SA_torispheroidal(D=3.0, f=1.0, k=0.1) == pytest.approx(expected, rel=1e-9)


def test_hemispherical_limit():
    # f = 0.5: (0.5 - k)/(f - k) = 1, so alpha_1 = 0.5 and a = 0.5
    # S_1 = 2*pi*D**2*0.5*0.5 = pi*D**2/2, S_2 = 0
    # D = 2 gives SA = 2*pi
    assert SA_torispheroidal(D=2.0, f=0.5, k=0.125) == pytest.approx(2.0*np.pi, rel=1e-9)


@pytest.mark.parametrize("D, f, k", [
    (1.0, 1.0, 0.06),
    (2.5, 0.9, 0.17),
    (0.3, 0.8, 0.154),
    (10.0, 1.2, 0.08),
])
def test_matches_surface_of_revolution_integral(D, f, k):
    # Area = 2*pi*integral(r ds) over a circular crown and a toroidal knuckle.
    # Crown: r = f*D*sin(t), ds = f*D*dt, 0 <= t <= phi
    # Knuckle: r = D*(0.5 - k + k*sin(t)), ds = k*D*dt, phi <= t <= pi/2
    # sin(phi) = (0.5 - k)/(f - k), which makes the two arcs tangent.
    phi = np.arcsin((0.5 - k)/(f - k))
    nodes, weights = np.polynomial.legendre.leggauss(40)

    def integrate(func, lo, hi):
        t = 0.5*(hi - lo)*nodes + 0.5*(hi + lo)
        return 0.5*(hi - lo)*np.sum(weights*func(t))

    crown = integrate(lambda t: f*D*np.sin(t)*f*D, 0.0, phi)
    knuckle = integrate(lambda t: D*(0.5 - k + k*np.sin(t))*k*D, phi, np.pi/2)
    expected = 2.0*np.pi*(crown + knuckle)
    assert SA_torispheroidal(D=D, f=f, k=k) == pytest.approx(expected, rel=1e-9)


@pytest.mark.parametrize("scale", [0.001, 3.0, 1000.0])
def test_area_scales_with_diameter_squared(scale):
    # alpha values are dimensionless, so SA(scale*D) = scale**2 * SA(D)
    base = SA_torispheroidal(D=1.0, f=1.0, k=0.06)
    scaled = SA_torispheroidal(D=scale, f=1.0, k=0.06)
    assert scaled == pytest.approx(base*scale**2, rel=1e-9)


# LOOKS WRONG: S_1 = 2*pi*D^2*f_d*alpha, expected 2*pi*D^2*f_d*alpha_1, because the spherical crown's depth is alpha_1 and using the full head depth does not reproduce the 6.0039 m^2 example.
# LOOKS WRONG: alpha = a/D_i with a never defined and alpha_2 given separately, expected a statement that a is the inside head depth and that alpha equals alpha_2, because S_2 only gives the knuckle area under that reading.
# LOOKS WRONG: the equations use f_d, f_k and D_i while the parameters are f, k and D, expected matching symbols or a stated mapping, because the correspondence is left to the reader.
