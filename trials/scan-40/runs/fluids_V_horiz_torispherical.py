import numpy as np
import pytest

from fluids.geometry import V_horiz_torispherical

# Definitions used below that follow from the geometry:
#   R = D/2
#   h1 = kD(1 - sin(alpha))  (height of the knuckle/dish tangent point, so g = R - h1)
#   A_f = R^2 acos((R-h)/R) - (R-h) sqrt(2Rh - h^2)  (filled circular segment)

NODES, WEIGHTS = np.polynomial.legendre.leggauss(200)


def integrate(func, a, b):
    # x = mid + half*sin(t) removes the square-root endpoint behaviour
    t = NODES * np.pi / 2
    mid, half = (a + b) / 2, (b - a) / 2
    x = mid + half * np.sin(t)
    return np.sum(WEIGHTS * np.pi / 2 * func(x) * half * np.cos(t))


def root(v):
    return np.sqrt(np.maximum(v, 0.0))


def reference(D, L, f, k, h, headonly=False):
    """Direct numerical evaluation of the documented equations."""
    R, a, r = D / 2, k * D, f * D
    alpha = np.arcsin((1 - 2 * k) / (2 * (f - k)))
    g, z = r * np.sin(alpha), r * np.cos(alpha)
    h1 = a * (1 - np.sin(alpha))
    h2 = D - h1
    a1 = r * (1 - np.cos(alpha))

    def n(x):
        return R - a + root(a**2 - x**2)

    def V1(height):
        w = R - height

        def integrand(x):
            nx = n(x)
            s = root(nx**2 - w**2)
            return nx**2 * np.arcsin(np.minimum(s / nx, 1.0)) - w * s

        X = root(2 * a * height - height**2)
        # integrate over [-X, X] and halve: the integrand is even in x
        return integrate(integrand, -X, X) / 2

    def V2(height):
        w = R - height

        def integrand(x):
            nx = n(x)
            return (nx**2 * (np.arccos(np.clip(w / nx, -1, 1))
                             - np.arccos(np.clip(g / nx, -1, 1)))
                    - w * root(nx**2 - w**2) + g * root(nx**2 - g**2))

        X = a * np.cos(alpha)
        return integrate(integrand, -X, X) / 2

    def V3(height):
        w = R - height
        integral = integrate(
            lambda x: (r**2 - x**2) * np.arctan(root(g**2 - x**2) / z), w, g)
        return integral - z / 2 * (
            g**2 * np.arccos(np.clip(w / g, -1, 1)) - w * root(g**2 - w**2))

    V3max = np.pi * a1 / 6 * (3 * g**2 + a1**2)

    if h <= h1:
        head = V1(h)
    elif h < h2:
        head = V1(h1) + V2(h) + V3(h)
    else:
        head = 2 * V1(h1) - V1(D - h) + V2(h2) + V3max

    if headonly:
        return head
    w = R - h
    Af = R**2 * np.arccos(np.clip(w / R, -1, 1)) - w * root(2 * R * h - h**2)
    return Af * L + 2 * head


def full_head(D, f, k):
    """Closed form of one full head as a solid of revolution."""
    R, a, r = D / 2, k * D, f * D
    alpha = np.arcsin((1 - 2 * k) / (2 * (f - k)))
    c = R - a
    X = a * np.cos(alpha)
    # knuckle: pi * integral_0^X (c + sqrt(a^2 - x^2))^2 dx
    #   = pi * [c^2 X + c (X a sin(alpha) + a^2 (pi/2 - alpha)) + a^2 X - X^3/3]
    knuckle = np.pi * (c**2 * X
                       + c * (X * a * np.sin(alpha) + a**2 * (np.pi / 2 - alpha))
                       + a**2 * X - X**3 / 3)
    # dish: spherical cap pi a1/6 (3 g^2 + a1^2)
    g, a1 = r * np.sin(alpha), r * (1 - np.cos(alpha))
    return knuckle + np.pi * a1 / 6 * (3 * g**2 + a1**2)


SHAPES = [(1.0, 0.06), (0.9, 0.17), (1.5, 0.1)]


def test_documented_example():
    # documented: V/231 = 2028.62667 US gal (231 in^3 per gal)
    V = V_horiz_torispherical(D=108., L=156., f=1., k=0.06, h=36)
    assert V / 231. == pytest.approx(2028.62667, rel=1e-8)


@pytest.mark.parametrize("f,k", SHAPES)
def test_empty_tank_is_zero(f, k):
    # h = 0: A_f = 0 and the V1 upper limit is 0
    assert V_horiz_torispherical(2.0, 3.0, f, k, 0.0) == pytest.approx(0.0, abs=1e-10)


@pytest.mark.parametrize("f,k", SHAPES)
def test_full_tank(f, k):
    # pi R^2 L + 2 * full head = pi*1*3 + 2 * full_head
    expected = np.pi * 1.0**2 * 3.0 + 2 * full_head(2.0, f, k)
    assert V_horiz_torispherical(2.0, 3.0, f, k, 2.0) == pytest.approx(expected, rel=1e-7)


@pytest.mark.parametrize("f,k", SHAPES)
def test_full_head_only(f, k):
    assert V_horiz_torispherical(2.0, 3.0, f, k, 2.0, headonly=True) == pytest.approx(
        full_head(2.0, f, k), rel=1e-7)


@pytest.mark.parametrize("f,k", SHAPES)
def test_half_full_tank(f, k):
    # by symmetry, h = R holds half: (pi*1*3)/2 + full_head
    expected = np.pi * 3.0 / 2 + full_head(2.0, f, k)
    assert V_horiz_torispherical(2.0, 3.0, f, k, 1.0) == pytest.approx(expected, rel=1e-7)


@pytest.mark.parametrize("f,k", SHAPES)
@pytest.mark.parametrize("fraction", [0.01, 0.02, 0.1, 0.36, 0.5, 0.75, 0.9, 0.98, 0.995])
@pytest.mark.parametrize("headonly", [False, True])
def test_matches_documented_equations(f, k, fraction, headonly):
    D, L = 2.5, 4.0
    h = fraction * D
    expected = reference(D, L, f, k, h, headonly)
    result = V_horiz_torispherical(D, L, f, k, h, headonly=headonly)
    assert result == pytest.approx(expected, rel=1e-6)


@pytest.mark.parametrize("f,k", SHAPES)
@pytest.mark.parametrize("which", ["h1", "h2"])
def test_continuity_at_region_boundaries(f, k, which):
    D = 2.0
    alpha = np.arcsin((1 - 2 * k) / (2 * (f - k)))
    h1 = k * D * (1 - np.sin(alpha))
    h = h1 if which == "h1" else D - h1
    below = V_horiz_torispherical(D, 3.0, f, k, h - 1e-9)
    above = V_horiz_torispherical(D, 3.0, f, k, h + 1e-9)
    assert above == pytest.approx(below, abs=1e-6)


@pytest.mark.parametrize("h,expected", [
    # k = 0.5, f = 1 gives alpha = 0, so each head is a hemisphere, R = 1
    # A_f L = (acos(0.5) - 0.5*sqrt(0.75))*3 = 0.6141848*3 = 1.8425545
    # head = pi h^2 (3R-h)/6 = pi*0.25*2.5/6 = 0.3272492
    # total = 1.8425545 + 2*0.3272492 = 2.4970530
    (0.5, (np.arccos(0.5) - 0.5 * np.sqrt(0.75)) * 3 + 2 * np.pi * 0.25 * 2.5 / 6),
    # full - V(0.5) = (3 pi + 4 pi/3) - 2.4970530 = 11.1165152
    (1.5, 3 * np.pi + 4 * np.pi / 3
     - ((np.arccos(0.5) - 0.5 * np.sqrt(0.75)) * 3 + 2 * np.pi * 0.25 * 2.5 / 6)),
    # full: 3 pi + 4 pi/3 = 13.6135682
    (2.0, 3 * np.pi + 4 * np.pi / 3),
])
def test_hemispherical_limit(h, expected):
    assert V_horiz_torispherical(2.0, 3.0, 1.0, 0.5, h) == pytest.approx(expected, rel=1e-7)


# NOT SETTLED: f = k = 0.5 (a hemispherical head) makes alpha = asin(0/0) in the documented equation; should the function return the hemisphere volume (which I would expect) or raise an error?
# NOT SETTLED: the piecewise equation stops at h = D and no overfill behaviour is stated; should h > D raise an error, be clamped to the full volume, or return something else?
