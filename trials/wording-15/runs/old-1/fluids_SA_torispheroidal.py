import numpy as np
import pytest

from fluids.geometry import SA_torispheroidal


def expected_area(D, f, k):
    # Full head: alpha = alpha_2 (total depth / D), and the spherical cap
    # ends at alpha_1, so S1 uses alpha_1.
    a1 = f * (1 - np.sqrt(1 - ((0.5 - k) / (f - k)) ** 2))
    a2 = f - np.sqrt(f**2 - 2 * f * k + k - 0.25)
    S1 = 2 * np.pi * D**2 * f * a1
    S2 = 2 * np.pi * D**2 * k * (
        a2 - a1 + (0.5 - k) * (np.arcsin((a2 - a2) / k) - np.arcsin((a1 - a2) / k))
    )
    return S1 + S2


def test_documented_example():
    # sin(phi) = 0.437637795/0.977007874 = 0.447937; cos(phi) = 0.894065
    # a1 = 1.039370079*(1 - 0.894065) = 0.110105
    # a2 - a1 = k*cos(phi) = 0.055756
    # S = 2*pi*2.54^2*(f*a1 + k*(0.055756 + 0.437638*1.10627)) = 6.0039 m^2
    result = SA_torispheroidal(D=2.54, f=1.039370079, k=0.062362205)
    assert result == pytest.approx(6.00394283477063, rel=1e-10)


def test_thirty_degree_crown_angle():
    # f=0.9, k=0.1: sin(phi) = 0.4/0.8 = 0.5, cos(phi) = sqrt(3)/2
    # a1 = 0.9*(1 - sqrt(3)/2), a2 - a1 = 0.1*sqrt(3)/2
    # asin((a2 - a1)/k) = pi/3
    D = 2.0
    expected = 2 * np.pi * D**2 * (
        0.9 * 0.9 * (1 - np.sqrt(3) / 2)
        + 0.1 * (0.1 * np.sqrt(3) / 2 + 0.4 * np.pi / 3)
    )
    assert SA_torispheroidal(D, 0.9, 0.1) == pytest.approx(expected, rel=1e-10)


def test_three_four_five_triangle_geometry():
    # f=0.7, k=0.2: sin(phi) = 0.3/0.5 = 0.6, cos(phi) = 0.8
    # a1 = 0.7*(1 - 0.8) = 0.14
    # a2 = 0.7 - sqrt(0.49 - 0.28 + 0.2 - 0.25) = 0.7 - 0.4 = 0.3
    # S = 2*pi*D^2*(0.7*0.14 + 0.2*(0.16 + 0.3*acos(0.6)))
    D = 3.0
    expected = 2 * np.pi * D**2 * (0.098 + 0.2 * (0.16 + 0.3 * np.arccos(0.6)))
    assert SA_torispheroidal(D, 0.7, 0.2) == pytest.approx(expected, rel=1e-10)


def test_hemispherical_limit():
    # f=0.5: a1 = a2 = 0.5, so S1 = 2*pi*D^2*0.5*0.5 and S2 = 0
    # S = pi*D^2/2
    D = 1.7
    assert SA_torispheroidal(D, 0.5, 0.25) == pytest.approx(np.pi * D**2 / 2, rel=1e-10)


@pytest.mark.parametrize(
    "D, f, k",
    [
        (1.0, 1.0, 0.06),  # ASME flanged and dished
        (2.5, 0.9, 0.17),  # 2:1 semi-elliptical approximation
        (0.3, 0.8, 0.154),  # DIN 28013 style
        (4.0, 1.0, 0.1),  # DIN 28011 style
        (10.0, 1.5, 0.06),
    ],
)
def test_matches_documented_equation(D, f, k):
    # Expected value is S1 + S2 from expected_area above
    assert SA_torispheroidal(D, f, k) == pytest.approx(expected_area(D, f, k), rel=1e-10)


@pytest.mark.parametrize("f, k", [(1.0, 0.06), (0.9, 0.17), (0.7, 0.2)])
def test_matches_surface_of_revolution(f, k):
    # Independent check: integrate 2*pi*r ds over the crown and the knuckle.
    # Crown: radius f*D, r = f*D*sin(t), t from 0 to phi
    # Knuckle: r = (0.5 - k)*D + k*D*sin(t), t from phi to pi/2
    D = 2.0
    phi = np.arcsin((0.5 - k) / (f - k))
    nodes, weights = np.polynomial.legendre.leggauss(40)

    def integrate(func, lo, hi):
        t = 0.5 * (hi - lo) * nodes + 0.5 * (hi + lo)
        return 0.5 * (hi - lo) * np.sum(weights * func(t))

    crown = integrate(lambda t: 2 * np.pi * (f * D) ** 2 * np.sin(t), 0, phi)
    knuckle = integrate(
        lambda t: 2 * np.pi * ((0.5 - k) * D + k * D * np.sin(t)) * k * D,
        phi,
        np.pi / 2,
    )
    assert SA_torispheroidal(D, f, k) == pytest.approx(crown + knuckle, rel=1e-10)


def test_area_scales_with_diameter_squared():
    # f and k are dimensionless, so tripling D multiplies the area by 3^2 = 9
    small = SA_torispheroidal(1.0, 1.0, 0.06)
    large = SA_torispheroidal(3.0, 1.0, 0.06)
    assert large == pytest.approx(9 * small, rel=1e-12)


# LOOKS WRONG: S_1 = 2*pi*D^2*f_d*alpha is stated, I would expect S_1 = 2*pi*D^2*f_d*alpha_1 for a full head, because the spherical crown ends at alpha_1 and using the full depth counts part of the knuckle height as sphere.
# LOOKS WRONG: alpha = a/D_i is stated with "a" never defined, I would expect alpha = alpha_2 for a full head, because the equations were adapted to the whole head, whose depth ratio is alpha_2.
