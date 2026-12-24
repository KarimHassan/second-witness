import numpy as np
import pytest

from fluids.geometry import SA_torispheroidal


def expected_area(D, f, k):
    # alpha_1 = spherical cap depth / D
    a1 = f * (1.0 - np.sqrt(1.0 - ((0.5 - k) / (f - k)) ** 2))
    # alpha_2 = f - sqrt(f^2 - 2fk + k - 0.25)
    a2 = f - np.sqrt(f**2 - 2.0 * f * k + k - 0.25)
    # full head: alpha = a/D = alpha_2
    a = a2
    # S1 is the spherical cap, 2*pi*R*h, so it uses alpha_1 (see note below)
    S1 = 2.0 * np.pi * D**2 * f * a1
    S2 = 2.0 * np.pi * D**2 * k * (
        a - a1 + (0.5 - k) * (np.arcsin((a - a2) / k) - np.arcsin((a1 - a2) / k))
    )
    return S1 + S2


def test_documented_example():
    # alpha_1 = 0.1101054, alpha_2 = 0.1658613
    # S1 = 2*pi*2.54^2 * 1.039370079 * 0.1101054 = 4.63902
    # S2 = 2*pi*2.54^2 * 0.062362205 * (0.0557559 + 0.4376378*1.106341) = 1.36492
    # S1 + S2 = 6.00394
    assert SA_torispheroidal(D=2.54, f=1.039370079, k=0.062362205) == pytest.approx(
        6.00394283477063, rel=1e-9
    )


def test_closed_form_sixty_degree_knuckle():
    # f=0.9, k=0.1: (0.5-k)/(f-k) = 0.4/0.8 = 0.5
    # alpha_1 = 0.9*(1 - sqrt(3)/2) = 0.1205771
    # alpha_2 = 0.9 - 0.8*sqrt(3)/2 = 0.2071797
    # alpha_2 - alpha_1 = 0.1*sqrt(3)/2; arcsin(sqrt(3)/2) = pi/3
    # SA/D^2 = 2*pi*(0.9*alpha_1 + 0.1*(0.1*sqrt(3)/2 + 0.4*pi/3)) = 0.99945
    D = 3.0
    expected = 2 * np.pi * D**2 * (
        0.9 * 0.9 * (1 - np.sqrt(3) / 2)
        + 0.1 * (0.1 * np.sqrt(3) / 2 + 0.4 * np.pi / 3)
    )
    assert SA_torispheroidal(D, 0.9, 0.1) == pytest.approx(expected, rel=1e-10)


@pytest.mark.parametrize("f", [0.75, 1.0, 2.0])
def test_half_diameter_knuckle_is_hemisphere(f):
    # k=0.5: alpha_1 = 0, alpha_2 = f - (f - 0.5) = 0.5
    # S1 = 0; S2 = 2*pi*D^2*0.5*0.5 = pi*D^2/2 = 2*pi for D=2
    assert SA_torispheroidal(2.0, f, 0.5) == pytest.approx(2.0 * np.pi, rel=1e-10)


@pytest.mark.parametrize(
    "D, f, k",
    [
        (1.0, 1.0, 0.06),  # ASME flanged and dished proportions
        (2.0, 0.9, 0.17),  # 2:1 semi-elliptical approximation
        (0.5, 0.8, 0.154),  # DIN 28013 proportions
        (4.0, 1.0, 0.1),  # DIN 28011 proportions
        (10.0, 1.5, 0.08),
    ],
)
def test_matches_documented_equation(D, f, k):
    # expected = S1 + S2, arithmetic as written out in expected_area
    assert SA_torispheroidal(D, f, k) == pytest.approx(
        expected_area(D, f, k), rel=1e-10
    )


@pytest.mark.parametrize("f, k", [(1.0, 0.06), (0.9, 0.17), (1.2, 0.3)])
def test_matches_surface_of_revolution(f, k):
    D = 1.7
    # junction angle from the axis: sin(phi) = (0.5 - k)/(f - k)
    phi = np.arcsin((0.5 - k) / (f - k))
    # spherical cap: 2*pi*(f*D)^2*(1 - cos(phi))
    cap = 2 * np.pi * (f * D) ** 2 * (1 - np.cos(phi))
    # knuckle: integral of 2*pi*r ds, r = D*(0.5 - k + k*sin(t)), ds = k*D*dt
    # from phi to pi/2
    knuckle = 2 * np.pi * k * D**2 * (
        (0.5 - k) * (np.pi / 2 - phi) + k * np.cos(phi)
    )
    assert SA_torispheroidal(D, f, k) == pytest.approx(cap + knuckle, rel=1e-10)


def test_area_scales_with_diameter_squared():
    # every term has D^2, so SA(3D)/SA(D) = 3^2 = 9
    assert SA_torispheroidal(3.0, 1.0, 0.06) == pytest.approx(
        9.0 * SA_torispheroidal(1.0, 1.0, 0.06), rel=1e-12
    )

# NOT SETTLED: S1 is written with alpha, but the cap area and the documented example require alpha_1 (tests use alpha_1); should the equation read S1 = 2*pi*D^2*f_d*alpha_1?
# NOT SETTLED: alpha = a/D_i never defines a; I took it as the head depth without straight flange (alpha = alpha_2), which agrees with the example; can the documentation state this?
# NOT SETTLED: k = 0 (dish with no knuckle) divides by zero inside arcsin; should it return the limit 2*pi*D^2*f*(f - sqrt(f^2 - 0.25)), as I would expect, or raise?
# NOT SETTLED: f = k = 0.5 (exact hemisphere) makes alpha_1 contain 0/0; should it return pi*D^2/2, as I would expect, or raise?
