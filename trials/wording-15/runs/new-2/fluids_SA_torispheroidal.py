import numpy as np
import pytest

from fluids.geometry import SA_torispheroidal


# The documented S1 = 2*pi*D^2*f*alpha is taken as a typo for alpha_1:
# the dish is a spherical cap of radius f*D and depth alpha_1*D.
# Only the alpha_1 form reproduces the documented example and the hemisphere limit.
# For a full head, alpha = a/D is the total depth, which equals alpha_2,
# so asin((alpha - alpha_2)/k) = asin(0) = 0.
def documented_area(D, f, k):
    alpha_1 = f*(1 - np.sqrt(1 - ((0.5 - k)/(f - k))**2))
    alpha_2 = f - np.sqrt(f**2 - 2*f*k + k - 0.25)
    alpha = alpha_2
    S1 = 2*np.pi*D**2*f*alpha_1
    S2 = 2*np.pi*D**2*k*(alpha - alpha_1 + (0.5 - k)*(
        np.arcsin((alpha - alpha_2)/k) - np.arcsin((alpha_1 - alpha_2)/k)))
    return S1 + S2


def integrated_area(D, f, k, n=20000):
    # Midpoint integration of 2*pi*r ds along the meridian.
    # phi is the angle between the surface normal and the axis.
    # Dish: r = f*sin(phi), ds = f*dphi, phi from 0 to phi_1.
    # Knuckle: r = 0.5 - k + k*sin(phi), ds = k*dphi, phi from phi_1 to pi/2.
    phi_1 = np.arcsin((0.5 - k)/(f - k))
    h_d = phi_1/n
    h_k = (np.pi/2 - phi_1)/n
    mid = np.arange(n) + 0.5
    dish = np.sum(f*np.sin(mid*h_d))*f*h_d
    knuckle = np.sum(0.5 - k + k*np.sin(phi_1 + mid*h_k))*k*h_k
    return 2*np.pi*D**2*(dish + knuckle)


def test_documented_example():
    # alpha_1 = 1.039370079*(1 - sqrt(1 - (0.437637795/0.977007874)^2)) = 0.1101054
    # alpha_2 = 1.039370079 - 0.977007874*0.8940652 = 0.1658613
    # S1 = 2*pi*2.54^2*1.039370079*0.1101054 = 4.63902
    # S2 = 2*pi*2.54^2*0.062362205*(0.0557559 + 0.437637795*1.106350) = 1.36493
    # S1 + S2 = 6.00395, documented as 6.00394283477063
    result = SA_torispheroidal(D=2.54, f=1.039370079, k=0.062362205)
    assert result == pytest.approx(6.00394283477063, rel=1e-9)


def test_f1_k01_closed_form():
    # (0.5-0.1)/(1-0.1) = 4/9, so alpha_1 = 1 - sqrt(65)/9
    # alpha_2 = 1 - sqrt(0.65); alpha_2 - alpha_1 = sqrt(65)/90
    # -asin((alpha_1 - alpha_2)/0.1) = asin(sqrt(65)/9) = acos(4/9)
    # SA = 2*pi*(alpha_1 + 0.1*(sqrt(65)/90 + 0.4*acos(4/9))) = 0.98999 for D=1
    expected = 2*np.pi*(1 - np.sqrt(65)/9
                        + 0.1*(np.sqrt(65)/90 + 0.4*np.arccos(4/9)))
    assert SA_torispheroidal(D=1.0, f=1.0, k=0.1) == pytest.approx(expected, rel=1e-10)


def test_f1_k006_closed_form():
    # (0.5-0.06)/(1-0.06) = 22/47, so alpha_1 = 1 - sqrt(1725)/47
    # alpha_2 = 1 - sqrt(1 - 0.12 + 0.06 - 0.25) = 1 - sqrt(0.69)
    # knuckle angle = acos(22/47)
    # SA = 2*pi*3^2*(alpha_1 + 0.06*(alpha_2 - alpha_1 + 0.44*acos(22/47)))
    alpha_1 = 1 - np.sqrt(1725)/47
    alpha_2 = 1 - np.sqrt(0.69)
    expected = 18*np.pi*(alpha_1 + 0.06*(alpha_2 - alpha_1 + 0.44*np.arccos(22/47)))
    assert SA_torispheroidal(D=3.0, f=1.0, k=0.06) == pytest.approx(expected, rel=1e-10)


@pytest.mark.parametrize("D, f, k", [
    (0.3, 1.0, 0.06),
    (1.0, 0.8, 0.1),
    (2.0, 0.8, 0.154),
    (5.0, 0.9, 0.17),
    (12.0, 1.5, 0.08),
])
def test_matches_documented_equations(D, f, k):
    # Expected = S1 + S2 as evaluated term by term in documented_area
    expected = documented_area(D, f, k)
    assert SA_torispheroidal(D, f, k) == pytest.approx(expected, rel=1e-10)


@pytest.mark.parametrize("D, f, k", [
    (1.0, 1.0, 0.06),
    (2.5, 1.0, 0.1),
    (4.0, 0.8, 0.154),
    (0.7, 2.0, 0.03),
])
def test_matches_surface_of_revolution(D, f, k):
    # Expected = 2*pi*integral(r ds) over dish and knuckle arcs
    expected = integrated_area(D, f, k)
    assert SA_torispheroidal(D, f, k) == pytest.approx(expected, rel=1e-7)


@pytest.mark.parametrize("k", [0.125, 0.25])
def test_hemisphere_when_dish_radius_is_half_diameter(k):
    # f = 0.5: alpha_1 = alpha_2 = 0.5, S2 = 0
    # SA = 2*pi*D^2*0.5*0.5 = pi*D^2/2 = 2*pi for D=2
    assert SA_torispheroidal(D=2.0, f=0.5, k=k) == pytest.approx(2*np.pi, rel=1e-10)


def test_scales_with_diameter_squared():
    # f and k are dimensionless, so SA(3.7 m) = 3.7^2 * SA(1 m) = 13.69*SA(1 m)
    small = SA_torispheroidal(D=1.0, f=1.0, k=0.06)
    large = SA_torispheroidal(D=3.7, f=1.0, k=0.06)
    assert large == pytest.approx(13.69*small, rel=1e-12)


# LOOKS WRONG: S_1 is stated as 2*pi*D^2*f_d*alpha, but it should use alpha_1, because the dish cap depth is alpha_1*D; using the full-head alpha gives about 8.35 instead of 6.004 m^2 for the documented example.
# LOOKS WRONG: alpha = a/D_i is given without defining a, but a full head needs a = alpha_2*D_i (the total head depth), which the documentation should state.
