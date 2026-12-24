import numpy as np
import pytest

from fluids.geometry import SA_torispheroidal


def _area_by_integration(D, f, k):
    # Surface of revolution, SA = integral of 2*pi*r ds, over the two arcs.
    # phi = asin((0.5 - k)/(f - k)) is where dish and knuckle are tangent.
    # Dish: r = f*D*sin(t), ds = f*D dt, t from 0 to phi
    # Knuckle: r = (0.5 - k)*D + k*D*sin(t), ds = k*D dt, t from phi to pi/2
    nodes, weights = np.polynomial.legendre.leggauss(40)
    phi = np.arcsin((0.5 - k) / (f - k))

    def integrate(func, lo, hi):
        t = 0.5 * (hi - lo) * nodes + 0.5 * (hi + lo)
        return 0.5 * (hi - lo) * np.sum(weights * func(t))

    dish = integrate(lambda t: 2 * np.pi * (f * D) ** 2 * np.sin(t), 0.0, phi)
    knuckle = integrate(
        lambda t: 2 * np.pi * ((0.5 - k) + k * np.sin(t)) * k * D ** 2,
        phi,
        np.pi / 2,
    )
    return dish + knuckle


def test_documented_example():
    # fD = 2.64, kD = 0.1584, s = 1.1116/2.4816 = 0.447936815
    # cos(phi) = sqrt(1 - s^2) = 0.894065216
    # S1 = 2*pi*2.64*(2.64*(1 - 0.894065216)) = 4.639021
    # S2 = 2*pi*0.1584*(0.1584*0.894065216 + 1.1116*1.106339972) = 1.364922
    # S1 + S2 = 6.003943
    result = SA_torispheroidal(D=2.54, f=1.039370079, k=0.062362205)
    assert result == pytest.approx(6.00394283477063, rel=1e-9)


def test_asme_flanged_and_dished_head():
    # D = 1, f = 1, k = 0.06, s = 0.44/0.94 = 0.468085106
    # alpha1 = 1 - sqrt(1 - s^2) = 1 - 0.88368339 = 0.11631661
    # alpha - alpha1 = 0.06*0.88368339 = 0.05302100
    # asin((alpha - alpha1)/k) = acos(s) = 1.08367375
    # S2/(2*pi) = 0.06*(0.05302100 + 0.44*1.08367375) = 0.03179025
    # SA = 2*pi*(0.11631661 + 0.03179025) = 0.930583
    assert SA_torispheroidal(1.0, 1.0, 0.06) == pytest.approx(0.930583, rel=1e-5)


def test_klopper_head():
    # D = 1, f = 1, k = 0.1, s = 4/9
    # alpha1 = 1 - sqrt(65)/9 = 0.104193584
    # alpha - alpha1 = 0.1*0.895806416 = 0.089580642
    # acos(4/9) = 1.110242325
    # S2/(2*pi) = 0.1*(0.089580642 + 0.4*1.110242325) = 0.053367757
    # SA = 2*pi*(0.104193584 + 0.053367757) = 0.989987
    assert SA_torispheroidal(1.0, 1.0, 0.1) == pytest.approx(0.989987, rel=1e-5)


def test_hemispherical_limit():
    # f = 0.5, k = 0.25: s = 0.25/0.25 = 1, so alpha1 = 0.5
    # alpha2 = 0.5 - sqrt(0.25 - 0.25 + 0.25 - 0.25) = 0.5
    # The head is a hemisphere: SA = pi*D^2/2 = pi*4/2 = 2*pi
    assert SA_torispheroidal(2.0, 0.5, 0.25) == pytest.approx(2 * np.pi, rel=1e-12)


@pytest.mark.parametrize(
    "D, f, k",
    [
        (1.0, 1.0, 0.06),
        (2.54, 1.039370079, 0.062362205),
        (0.3, 0.9, 0.17),
        (5.0, 0.8, 0.154),
        (12.0, 1.5, 0.08),
        (1.7, 0.7, 0.2),
    ],
)
def test_matches_integrated_surface_of_revolution(D, f, k):
    # Expected value is the quadrature of 2*pi*r ds over the head profile
    expected = _area_by_integration(D, f, k)
    assert SA_torispheroidal(D, f, k) == pytest.approx(expected, rel=1e-10)


@pytest.mark.parametrize("D", [0.01, 3.0, 250.0])
def test_area_scales_with_diameter_squared(D):
    # f and k are dimensionless, so SA(D) = D^2 * SA(1)
    # SA(1, 1, 0.06) = 0.930583 (derived above)
    assert SA_torispheroidal(D, 1.0, 0.06) == pytest.approx(0.930583 * D ** 2, rel=1e-5)


# LOOKS WRONG: S_1 = 2*pi*D^2*f_d*alpha is stated, I would expect S_1 = 2*pi*D^2*f_d*alpha_1, because the dish cap height is alpha_1; using the full depth alpha gives about 8.35 m^2 for the example instead of 6.0039 m^2.
# LOOKS WRONG: alpha = a/D_i is stated with `a` never defined, I would expect alpha = alpha_2 to be stated for a full head, because alpha_2 is the total head depth divided by D and is the value that makes S_2 the whole knuckle area.
