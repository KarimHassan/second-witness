import numpy as np
import pytest

from fluids.geometry import SA_torispheroidal


def _from_equation(D, f, k):
    # S1 uses alpha_1 (depth of the spherical cap) and alpha = alpha_2 (full head).
    # The docstring example confirms this reading.
    a1 = f * (1 - np.sqrt(1 - ((0.5 - k) / (f - k)) ** 2))
    a2 = f - np.sqrt(f**2 - 2 * f * k + k - 0.25)
    S1 = 2 * np.pi * D**2 * f * a1
    S2 = 2 * np.pi * D**2 * k * (
        a2 - a1
        + (0.5 - k) * (np.arcsin((a2 - a2) / k) - np.arcsin((a1 - a2) / k))
    )
    return S1 + S2


def _from_surface_of_revolution(D, f, k):
    # Independent check: integrate 2*pi*r ds over the dish arc and knuckle arc.
    x, w = np.polynomial.legendre.leggauss(60)
    join = np.arcsin((0.5 - k) / (f - k))

    # Dish: r = f*D*sin(t), ds = f*D*dt, 0 <= t <= join
    t = 0.5 * join * (x + 1)
    dish = 0.5 * join * np.sum(w * 2 * np.pi * f * D * np.sin(t) * f * D)

    # Knuckle: r = (0.5-k)*D + k*D*sin(t), ds = k*D*dt, join <= t <= pi/2
    half = 0.5 * (np.pi / 2 - join)
    t = join + half * (x + 1)
    r = (0.5 - k) * D + k * D * np.sin(t)
    knuckle = half * np.sum(w * 2 * np.pi * r * k * D)

    return dish + knuckle


def test_docstring_example():
    # alpha_1 = 1.039370079*(1 - 0.894065216) = 0.110105444
    # alpha_2 = 1.039370079 - 0.873508760 = 0.165861319
    # S1/(2 pi D^2) = 1.039370079*0.110105444 = 0.114440
    # S2/(2 pi D^2) = 0.062362205*(0.055756 + 0.437638*1.106340) = 0.033671
    # SA = 40.53664*(0.114440 + 0.033671) = 6.0039
    result = SA_torispheroidal(D=2.54, f=1.039370079, k=0.062362205)
    assert result == pytest.approx(6.00394283477063, rel=1e-9)


def test_thirty_degree_geometry_closed_form():
    # f=0.9, k=0.1: (0.5-k)/(f-k) = 0.5
    # alpha_1 = 0.9*(1 - sqrt(3)/2)
    # alpha_2 = 0.9 - 0.8*sqrt(3)/2
    # alpha_2 - alpha_1 = 0.1*sqrt(3)/2, so the arcsin difference is pi/3
    # SA = 2 pi (0.81*(1 - sqrt(3)/2) + 0.1*(0.05*sqrt(3) + 0.4*pi/3))
    #    = 2 pi (0.108519 + 0.050548) = 0.999451
    expected = 2 * np.pi * (
        0.81 * (1 - np.sqrt(3) / 2)
        + 0.1 * (0.05 * np.sqrt(3) + 0.4 * np.pi / 3)
    )
    assert SA_torispheroidal(D=1.0, f=0.9, k=0.1) == pytest.approx(expected, rel=1e-10)


@pytest.mark.parametrize("k", [0.125, 0.25])
def test_hemisphere_limit(k):
    # f=0.5: alpha_1 = alpha_2 = 0.5, so S2 = 0
    # SA = 2 pi D^2 * 0.5 * 0.5 = pi D^2 / 2; D=3 gives 4.5 pi
    assert SA_torispheroidal(D=3.0, f=0.5, k=k) == pytest.approx(4.5 * np.pi, rel=1e-9)


@pytest.mark.parametrize(
    "D, f, k",
    [
        (1.0, 1.0, 0.06),
        (2.0, 1.0, 0.1),
        (0.3, 0.8, 0.154),
        (5.0, 0.9, 0.17),
        (10.0, 1.5, 0.08),
    ],
)
def test_matches_documented_equation(D, f, k):
    # expected = 2 pi D^2 [f*alpha_1 + k*(alpha_2 - alpha_1
    #            - (0.5-k)*arcsin((alpha_1 - alpha_2)/k))]
    expected = _from_equation(D, f, k)
    assert SA_torispheroidal(D, f, k) == pytest.approx(expected, rel=1e-9)


@pytest.mark.parametrize(
    "D, f, k",
    [
        (2.54, 1.039370079, 0.062362205),
        (1.0, 1.0, 0.06),
        (4.0, 0.8, 0.154),
        (0.5, 2.0, 0.03),
    ],
)
def test_matches_numerical_surface_integral(D, f, k):
    # expected = integral of 2 pi r ds along the dish and knuckle arcs
    expected = _from_surface_of_revolution(D, f, k)
    assert SA_torispheroidal(D, f, k) == pytest.approx(expected, rel=1e-9)


def test_area_scales_with_diameter_squared():
    # Every term is D^2 times a dimensionless factor: (7/1)^2 = 49
    small = SA_torispheroidal(D=1.0, f=1.0, k=0.06)
    large = SA_torispheroidal(D=7.0, f=1.0, k=0.06)
    assert large == pytest.approx(49.0 * small, rel=1e-12)


def test_area_between_flat_disc_and_hemisphere():
    # D=2: flat disc = pi*2^2/4 = pi; hemisphere = pi*2^2/2 = 2 pi
    result = SA_torispheroidal(D=2.0, f=1.0, k=0.06)
    assert np.pi < result < 2 * np.pi


# LOOKS WRONG: S_1 = 2*pi*D^2*f_d*alpha is stated, but S_1 = 2*pi*D^2*f_d*alpha_1 is expected, because the spherical cap ends at depth alpha_1, S_2 starts there, and only alpha_1 is consistent with the example value 6.0039.
# LOOKS WRONG: alpha = a/D_i is stated without defining a, but for a full head alpha should equal alpha_2 (the total head depth over D), because the text says the equations are adapted to a full head.
