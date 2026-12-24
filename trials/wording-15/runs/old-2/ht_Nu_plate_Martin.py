import numpy as np
import pytest

from ht.conv_plate import Nu_plate_Martin


# Martin friction factor, from the cited sources:
#   1/sqrt(f) = cos(phi)/sqrt(b*tan(phi) + c*sin(phi) + f0/cos(phi))
#               + (1 - cos(phi))/sqrt(3.8*f1)
#
# 1999 form (written for the Fanning factor, so Darcy = 4*f):
#   b = 0.045, c = 0.09
#   Re < 2000:  f0 = 16/Re,                  f1 = 149/Re + 0.9625
#   Re >= 2000: f0 = (1.56 ln(Re) - 3)^-2,   f1 = 9.75/Re^0.289
#
# VDI Heat Atlas 2E form (written directly for the Darcy factor):
#   b = 0.18, c = 0.36
#   Re < 2000:  f0 = 64/Re,                     f1 = 597/Re + 3.85
#   Re >= 2000: f0 = (1.8 log10(Re) - 1.5)^-2,  f1 = 39/Re^0.289

def martin_darcy(Re, angle, variant):
    phi = np.radians(angle)
    if variant == "1999":
        b, c, factor = 0.045, 0.09, 4.0
        if Re < 2000:
            f0, f1 = 16.0 / Re, 149.0 / Re + 0.9625
        else:
            f0, f1 = (1.56 * np.log(Re) - 3.0) ** -2, 9.75 / Re ** 0.289
    else:
        b, c, factor = 0.18, 0.36, 1.0
        if Re < 2000:
            f0, f1 = 64.0 / Re, 597.0 / Re + 3.85
        else:
            f0, f1 = (1.8 * np.log10(Re) - 1.5) ** -2, 39.0 / Re ** 0.289
    inv_sqrt = (np.cos(phi) / np.sqrt(b * np.tan(phi) + c * np.sin(phi) + f0 / np.cos(phi))
                + (1.0 - np.cos(phi)) / np.sqrt(3.8 * f1))
    return factor * inv_sqrt ** -2


def expected_Nu(Re, Pr, angle, variant):
    fd = martin_darcy(Re, angle, variant)
    return 0.122 * Pr ** (1.0 / 3.0) * (fd * Re ** 2 * np.sin(np.radians(2.0 * angle))) ** 0.374


def test_documented_example():
    # f0 = (1.56*7.600902 - 3)^-2 = 0.012747; f1 = 9.75/2000^0.289 = 1.08395
    # 1/sqrt(f) = 1.98680 + 0.14432 = 2.13112; fd = 4*0.220188 = 0.88075
    # Nu = 0.122*0.887904*(0.88075*2000^2*1)^0.374 = about 30.43
    assert Nu_plate_Martin(Re=2000.0, Pr=0.7, chevron_angle=45.0) == pytest.approx(
        30.427601053757, rel=1e-10)


@pytest.mark.parametrize("Re, Pr, angle", [
    (200.0, 0.7, 45.0),    # laminar: 0.122*0.7^(1/3)*(fd*200^2*sin 90)^0.374
    (500.0, 5.0, 30.0),    # laminar: 0.122*5^(1/3)*(fd*500^2*sin 60)^0.374
    (1500.0, 30.0, 60.0),  # laminar: 0.122*30^(1/3)*(fd*1500^2*sin 120)^0.374
    (1999.0, 3.0, 10.0),   # laminar: 0.122*3^(1/3)*(fd*1999^2*sin 20)^0.374
    (2500.0, 0.7, 80.0),   # turbulent: 0.122*0.7^(1/3)*(fd*2500^2*sin 160)^0.374
    (5000.0, 7.0, 50.0),   # turbulent: 0.122*7^(1/3)*(fd*5000^2*sin 100)^0.374
    (10000.0, 2.0, 22.5),  # turbulent: 0.122*2^(1/3)*(fd*10000^2*sin 45)^0.374
])
@pytest.mark.parametrize("variant", ["1999", "VDI"])
def test_matches_documented_equation(Re, Pr, angle, variant):
    # fd is the Darcy factor of the selected variant, using the constants above
    result = Nu_plate_Martin(Re, Pr, angle, variant=variant)
    assert result == pytest.approx(expected_Nu(Re, Pr, angle, variant), rel=1e-10)


def test_default_variant_is_1999():
    # default must equal 0.122*4^(1/3)*(fd_1999*3000^2*sin 90)^0.374
    result = Nu_plate_Martin(3000.0, 4.0, 45.0)
    assert result == pytest.approx(expected_Nu(3000.0, 4.0, 45.0, "1999"), rel=1e-10)


@pytest.mark.parametrize("variant", ["1999", "VDI"])
def test_prandtl_one_third_power(variant):
    # Nu(Pr=8)/Nu(Pr=1) = 8^(1/3)/1 = 2
    high = Nu_plate_Martin(4000.0, 8.0, 40.0, variant=variant)
    low = Nu_plate_Martin(4000.0, 1.0, 40.0, variant=variant)
    assert high / low == pytest.approx(2.0, rel=1e-12)


# LOOKS WRONG: the VDI variant is said to increase the calculated friction slightly, but I would expect slightly lower values for Re >= 2000, because (1.8 log10(Re) - 1.5)^-2 is below 4*(1.56 ln(Re) - 3)^-2 and the other turbulent terms are equivalent; only the laminar branch (597 vs 4*149) is slightly higher.
