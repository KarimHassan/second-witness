import numpy as np
import pytest

from fluids.geometry import SA_torispheroidal


def expected_area(D, f, k):
    # Full head, from the documented equations:
    #   alpha_1 = depth of the spherical dish / D
    #   alpha_2 = total depth of the head / D
    #   S1 = 2*pi*D^2*f*alpha_1          (spherical cap: alpha stops at alpha_1)
    #   S2 is evaluated at alpha = alpha_2 (whole knuckle), so asin(0) = 0
    a1 = f * (1 - np.sqrt(1 - ((0.5 - k) / (f - k)) ** 2))
    a2 = f - np.sqrt(f**2 - 2 * f * k + k - 0.25)
    S1 = 2 * np.pi * D**2 * f * a1
    S2 = 2 * np.pi * D**2 * k * (
        a2 - a1 + (0.5 - k) * (np.arcsin(0.0) - np.arcsin((a1 - a2) / k))
    )
    return S1 + S2


def integrated_area(D, f, k, n=20000):
    # Independent check: integrate the surface of revolution (midpoint rule).
    # Dish: sphere of radius f*D, polar angle 0..theta0, sin(theta0) = (0.5-k)/(f-k)
    # Knuckle: torus, tube radius k*D, centre radius (0.5-k)*D, angle theta0..pi/2
    theta0 = np.arcsin((0.5 - k) / (f - k))
    h1 = theta0 / n
    t = (np.arange(n) + 0.5) * h1
    dish = np.sum(2 * np.pi * (f * D) ** 2 * np.sin(t)) * h1
    h2 = (np.pi / 2 - theta0) / n
    p = theta0 + (np.arange(n) + 0.5) * h2
    knuckle = np.sum(2 * np.pi * D**2 * ((0.5 - k) + k * np.sin(p)) * k) * h2
    return dish + knuckle


def test_documented_example():
    # f = 1.039370079, k = 0.062362205
    # a1 = 0.1101054, a2 = 0.1658613
    # S1/D^2 = 2*pi*1.039370079*0.1101054 = 0.719049
    # S2/D^2 = 2*pi*0.062362205*(0.0557559 + 0.4376378*1.106341) = 0.211563
    # SA = 0.930612 * 2.54^2 = 6.00394
    result = SA_torispheroidal(D=2.54, f=1.039370079, k=0.062362205)
    assert result == pytest.approx(6.00394283477063, rel=1e-9)


def test_asme_flanged_and_dished_head():
    # D = 1, f = 1, k = 0.06
    # a1 = 1 - sqrt(1 - (0.44/0.94)^2) = 0.1163166
    # a2 = 1 - sqrt(0.69) = 0.1693376
    # S1 = 2*pi*0.1163166 = 0.730839
    # S2 = 2*pi*0.06*(0.0530210 + 0.44*1.083673) = 0.199744
    # SA = 0.930583
    result = SA_torispheroidal(D=1.0, f=1.0, k=0.06)
    assert result == pytest.approx(0.930583, rel=1e-5)
    assert result == pytest.approx(expected_area(1.0, 1.0, 0.06), rel=1e-10)


@pytest.mark.parametrize(
    "D, f, k",
    [
        (1.0, 1.0, 0.1),
        (2.0, 0.9, 0.17),
        (3.5, 0.8, 0.154),
        (0.25, 1.2, 0.08),
        (10.0, 1.0, 0.06),
    ],
)
def test_matches_documented_equations(D, f, k):
    # Expected value is S1 + S2 as written out in expected_area
    assert SA_torispheroidal(D, f, k) == pytest.approx(
        expected_area(D, f, k), rel=1e-10
    )


@pytest.mark.parametrize(
    "D, f, k",
    [(1.0, 1.0, 0.06), (2.54, 1.039370079, 0.062362205), (4.0, 0.8, 0.2)],
)
def test_matches_numerical_surface_integral(D, f, k):
    # Expected value = dish integral + knuckle integral (see integrated_area)
    assert SA_torispheroidal(D, f, k) == pytest.approx(
        integrated_area(D, f, k), rel=1e-7
    )


@pytest.mark.parametrize("f", [0.75, 1.0, 1.5])
def test_knuckle_radius_half_diameter_is_hemisphere(f):
    # k = 0.5: a1 = 0, a2 = f - (f - 0.5) = 0.5, S1 = 0
    # S2 = 2*pi*D^2*0.5*0.5 = pi*D^2/2; D = 2 gives 2*pi
    assert SA_torispheroidal(2.0, f, 0.5) == pytest.approx(2 * np.pi, rel=1e-10)


def test_dish_radius_half_diameter_is_hemisphere():
    # f = 0.5, k = 0.25: a1 = a2 = 0.5
    # S1 = 2*pi*D^2*0.5*0.5 = pi*D^2/2, S2 = 0; D = 2 gives 2*pi
    assert SA_torispheroidal(2.0, 0.5, 0.25) == pytest.approx(2 * np.pi, rel=1e-10)


def test_vanishing_knuckle_is_spherical_cap():
    # k -> 0: a1 = 1 - sqrt(1 - 0.25) = 0.1339746, S2 -> 0
    # SA = 2*pi*1*(1 - sqrt(3)/2) = 0.841787 for D = 1
    expected = 2 * np.pi * (1 - np.sqrt(3) / 2)
    assert SA_torispheroidal(1.0, 1.0, 1e-9) == pytest.approx(expected, rel=1e-6)


def test_area_scales_with_diameter_squared():
    # f and k are dimensionless, so SA(3*D) = 9*SA(D)
    base = SA_torispheroidal(1.3, 1.0, 0.06)
    assert SA_torispheroidal(3.9, 1.0, 0.06) == pytest.approx(9 * base, rel=1e-10)


def test_area_between_flat_disk_and_hemisphere():
    # flat disk: pi/4 = 0.785398; hemisphere: pi/2 = 1.570796 (D = 1)
    result = SA_torispheroidal(1.0, 1.0, 0.06)
    assert np.pi / 4 < result < np.pi / 2


# LOOKS WRONG: S1 = 2*pi*D^2*f_d*alpha with alpha = a/D_i, I would expect alpha_1 in place of alpha for a full head, since the dish ends at depth alpha_1 and using the total depth overstates the area and contradicts the example.
# LOOKS WRONG: alpha = a/D_i is given with `a` never defined, I would expect a statement that alpha is the total head depth over diameter (alpha = alpha_2) for a full head, since S2 is only the whole knuckle with that value.
