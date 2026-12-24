import numpy as np
import pytest

from ht.conv_plate import Nu_plate_Martin


# Documented equation: Nu = 0.122 Pr^(1/3) [f_d Re^2 sin(2 phi)]^0.374
# f_d is Martin's Darcy friction factor:
#   1/sqrt(f_d) = cos(phi)/sqrt(b tan(phi) + c sin(phi) + f0/cos(phi))
#                 + (1 - cos(phi))/sqrt(3.8 f1)
# 1999 (Fanning form times 4): b = 0.18, c = 0.36
#   Re < 2000:  f0 = 64/Re,                      f1 = 4*(149/Re + 0.9625)
#   Re >= 2000: f0 = 4*(1.56 ln(Re) - 3)^-2,     f1 = 4*9.75 Re^-0.289
# VDI Heat Atlas 2E: b = 0.28, c = 0.36
#   Re < 2000:  f0 = 64/Re,                      f1 = 597/Re + 3.85
#   Re >= 2000: f0 = (1.8 log10(Re) - 1.5)^-2,   f1 = 39 Re^-0.289


def expected_nu(Re, Pr, angle, variant):
    phi = np.radians(angle)
    if variant == "1999":
        b = 0.18
        if Re < 2000:
            f0 = 64.0 / Re
            f1 = 4.0 * (149.0 / Re + 0.9625)
        else:
            f0 = 4.0 * (1.56 * np.log(Re) - 3.0) ** -2
            f1 = 4.0 * 9.75 * Re ** -0.289
    else:
        b = 0.28
        if Re < 2000:
            f0 = 64.0 / Re
            f1 = 597.0 / Re + 3.85
        else:
            f0 = (1.8 * np.log10(Re) - 1.5) ** -2
            f1 = 39.0 * Re ** -0.289
    inv_sqrt_fd = (
        np.cos(phi) / np.sqrt(b * np.tan(phi) + 0.36 * np.sin(phi) + f0 / np.cos(phi))
        + (1.0 - np.cos(phi)) / np.sqrt(3.8 * f1)
    )
    fd = inv_sqrt_fd ** -2
    return 0.122 * Pr ** (1.0 / 3.0) * (fd * Re ** 2 * np.sin(2.0 * phi)) ** 0.374


def test_documented_example():
    # f0 = 0.050985, f1 = 4.33578, fd = 0.88073
    # 0.122 * 0.7^(1/3) * (0.88073 * 2000^2 * sin 90)^0.374 = 30.4276
    result = Nu_plate_Martin(Re=2000.0, Pr=0.7, chevron_angle=45.0)
    assert result == pytest.approx(30.427601053757, rel=1e-9)


def test_1999_turbulent():
    # f0 = 4/(1.56 ln 10000 - 3)^2 = 0.030952, f1 = 39*10000^-0.289 = 2.7231
    # 1/sqrt(fd) = 0.603927 + 0.155434 = 0.759361, fd = 1.73422
    # 0.122 * 5^(1/3) * (1.73422 * 1e8 * sin 120)^0.374 = 238.46
    result = Nu_plate_Martin(Re=10000.0, Pr=5.0, chevron_angle=60.0, variant="1999")
    assert result == pytest.approx(expected_nu(10000.0, 5.0, 60.0, "1999"), rel=1e-8)
    assert result == pytest.approx(238.46, rel=1e-3)


def test_1999_laminar():
    # f0 = 64/500 = 0.128, f1 = 4*(149/500 + 0.9625) = 5.042
    # 1/sqrt(fd) = 1.318035 + 0.030608 = 1.348643, fd = 0.549796
    # 0.122 * 7^(1/3) * (0.549796 * 500^2 * sin 60)^0.374 = 18.466
    result = Nu_plate_Martin(Re=500.0, Pr=7.0, chevron_angle=30.0, variant="1999")
    assert result == pytest.approx(18.466, rel=1e-3)


def test_vdi_turbulent():
    # f0 = (1.8 log10 2000 - 1.5)^-2 = 0.050684, f1 = 39*2000^-0.289 = 4.33578
    # 1/sqrt(fd) = 0.908162 + 0.072158 = 0.980320, fd = 1.04055
    # 0.122 * 0.7^(1/3) * (1.04055 * 2000^2 * sin 90)^0.374 = 32.385
    result = Nu_plate_Martin(Re=2000.0, Pr=0.7, chevron_angle=45.0, variant="VDI")
    assert result == pytest.approx(expected_nu(2000.0, 0.7, 45.0, "VDI"), rel=1e-8)
    assert result == pytest.approx(32.385, rel=1e-3)


def test_vdi_laminar():
    # f0 = 64/500 = 0.128, f1 = 597/500 + 3.85 = 5.044
    # 1/sqrt(fd) = 1.237861 + 0.030601 = 1.268462, fd = 0.621498
    # 0.122 * 7^(1/3) * (0.621498 * 500^2 * sin 60)^0.374 = 19.332
    result = Nu_plate_Martin(Re=500.0, Pr=7.0, chevron_angle=30.0, variant="VDI")
    assert result == pytest.approx(expected_nu(500.0, 7.0, 30.0, "VDI"), rel=1e-8)
    assert result == pytest.approx(19.332, rel=1e-3)


@pytest.mark.parametrize("Re", [200.0, 1500.0, 3000.0, 10000.0])
@pytest.mark.parametrize("angle", [10.0, 45.0, 65.0, 80.0])
@pytest.mark.parametrize("variant", ["1999", "VDI"])
def test_matches_equation_over_range(Re, angle, variant):
    # 0.122 * 3^(1/3) * (fd * Re^2 * sin(2*angle))^0.374, fd as defined above
    # rel=1e-3 allows for rounding of the published laminar constants
    result = Nu_plate_Martin(Re=Re, Pr=3.0, chevron_angle=angle, variant=variant)
    assert result == pytest.approx(expected_nu(Re, 3.0, angle, variant), rel=1e-3)


def test_default_variant_is_1999():
    # same arithmetic as the 1999 laminar case: Nu = 18.466
    result = Nu_plate_Martin(Re=500.0, Pr=7.0, chevron_angle=30.0)
    assert result == pytest.approx(18.466, rel=1e-3)


@pytest.mark.parametrize("variant", ["1999", "VDI"])
def test_prandtl_one_third_power(variant):
    # Nu(Pr=8)/Nu(Pr=1) = 8^(1/3)/1^(1/3) = 2
    high = Nu_plate_Martin(Re=4000.0, Pr=8.0, chevron_angle=50.0, variant=variant)
    low = Nu_plate_Martin(Re=4000.0, Pr=1.0, chevron_angle=50.0, variant=variant)
    assert high / low == pytest.approx(2.0, rel=1e-12)


# LOOKS WRONG: the 0.374 power is said to be regressed with the Martin (1999) friction factor, I would expect the 1996 formulation, because reference [1], which the function cites for the method, was published in 1996.
