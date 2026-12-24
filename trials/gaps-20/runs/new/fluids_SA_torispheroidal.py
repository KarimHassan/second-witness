import numpy as np
import pytest

from fluids.geometry import SA_torispheroidal

# A full head is the crown cap plus the knuckle:
#   S1 = 2*pi*D^2*f*alpha_1              (spherical cap: 2*pi*R*h, R = f*D, h = alpha_1*D)
#   S2 = as documented, with alpha = alpha_2 (full head depth / D)


def test_documented_example():
    # f = 1.039370079, k = 0.062362205
    # (0.5-k)/(f-k) = 0.437637795/0.977007874 = 0.447937
    # s = sqrt(1 - 0.447937^2) = 0.894065
    # alpha_1 = f*(1-s) = 0.110105
    # alpha_2 - alpha_1 = k*s = 0.055756
    # delta_theta = asin(0) - asin(-s) = 1.106341
    # S1/(2*pi*D^2) = f*alpha_1 = 0.114440
    # S2/(2*pi*D^2) = k*(0.055756 + 0.437638*1.106341) = 0.033671
    # SA = 2*pi*2.54^2*(0.114440 + 0.033671) = 6.0039
    result = SA_torispheroidal(D=2.54, f=1.039370079, k=0.062362205)
    assert result == pytest.approx(6.00394283477063, rel=1e-9)


def test_f_1_k_0p1_hand_calculation():
    # (0.5-k)/(f-k) = 4/9, s = sqrt(65)/9 = 0.8958064
    # alpha_1 = 1 - s = 0.1041936
    # alpha_2 - alpha_1 = k*s = 0.0895806
    # delta_theta = asin(s) = pi/2 - asin(4/9) = 1.5707963 - 0.4605540 = 1.1102423
    # S2/(2*pi) = 0.1*(0.0895806 + 0.4*1.1102423) = 0.0533678
    # SA = 2*pi*(0.1041936 + 0.0533678) = 0.989988
    assert SA_torispheroidal(D=1.0, f=1.0, k=0.1) == pytest.approx(0.989988, rel=1e-5)


@pytest.mark.parametrize("D", [0.3, 1.0, 4.0])
@pytest.mark.parametrize("k", [0.125, 0.25])
def test_hemisphere_limit(D, k):
    # f = 0.5: alpha_1 = alpha_2 = 0.5, so the knuckle term is zero
    # SA = 2*pi*D^2*0.5*0.5 = pi*D^2/2
    assert SA_torispheroidal(D=D, f=0.5, k=k) == pytest.approx(np.pi * D**2 / 2, rel=1e-9)


def test_vanishing_knuckle_approaches_spherical_cap():
    # k -> 0, f = 1: cap height/D = 1 - sqrt(1 - 0.25) = 0.1339746
    # SA = 2*pi*1*0.1339746*D^2 = 0.841787*4 = 3.367149 for D = 2
    assert SA_torispheroidal(D=2.0, f=1.0, k=1e-7) == pytest.approx(3.367149, rel=1e-5)


@pytest.mark.parametrize("D, f, k", [
    (1.0, 1.0, 0.06),
    (2.0, 1.0, 0.1),
    (2.54, 1.039370079, 0.062362205),
    (3.0, 0.8, 0.154),
    (0.5, 0.9, 0.17),
    (5.0, 1.5, 0.1),
])
def test_matches_numerical_surface_of_revolution(D, f, k):
    # Integrate 2*pi*radius*ds along the meridian by the midpoint rule.
    # phi = tangent angle from the axis = asin((0.5-k)/(f-k))
    # crown:   radius = f*D*sin(t),          ds = f*D*dt,  t in [0, phi]
    # knuckle: radius = D*(0.5-k + k*sin(t)), ds = k*D*dt, t in [phi, pi/2]
    n = 20000
    phi = np.arcsin((0.5 - k) / (f - k))

    dt = phi / n
    t = (np.arange(n) + 0.5) * dt
    crown = np.sum(2 * np.pi * f * D * np.sin(t) * f * D) * dt

    dt = (np.pi / 2 - phi) / n
    t = phi + (np.arange(n) + 0.5) * dt
    knuckle = np.sum(2 * np.pi * D * (0.5 - k + k * np.sin(t)) * k * D) * dt

    assert SA_torispheroidal(D=D, f=f, k=k) == pytest.approx(crown + knuckle, rel=1e-7)


@pytest.mark.parametrize("scale", [0.01, 3.0, 100.0])
def test_area_scales_with_diameter_squared(scale):
    # Every term is D^2 times a function of f and k only
    base = SA_torispheroidal(D=1.0, f=1.0, k=0.1)
    assert SA_torispheroidal(D=scale, f=1.0, k=0.1) == pytest.approx(base * scale**2, rel=1e-12)


# LOOKS WRONG: S_1 = 2*pi*D^2*f_d*alpha is stated, I expect S_1 = 2*pi*D^2*f_d*alpha_1, because the crown cap height is alpha_1*D, and by hand alpha_1 reproduces the 6.0039 example while the full depth gives about 8.35.
# LOOKS WRONG: alpha = a/D_i is stated with "a" never defined, I expect alpha = alpha_2 for a full head, because alpha_2 is the total head depth divided by D.
