import numpy as np
import pytest

from ht.conv_plate import Nu_plate_Martin

# Friction factors are Darcy factors from Martin's correlation:
#   1/sqrt(f) = cos(p)/sqrt(b*tan(p) + c*sin(p) + f0/cos(p)) + (1 - cos(p))/sqrt(3.8*f1)
# 1999: b=0.18, c=0.36
#   Re < 2000:  f0 = 64/Re,                      f1 = 597/Re + 3.85
#   Re >= 2000: f0 = 4*(1.56*ln(Re) - 3)^-2,     f1 = 39*Re^-0.289
# VDI:  b=0.28, c=0.36
#   Re < 2000:  f0 = 64/Re,                      f1 = 597/Re + 3.85
#   Re >= 2000: f0 = (1.8*log10(Re) - 1.5)^-2,   f1 = 39*Re^-0.289


def darcy_friction(Re, angle, variant):
    p = np.radians(angle)
    if Re < 2000:
        f0 = 64.0 / Re
        f1 = 597.0 / Re + 3.85
    else:
        if variant == "1999":
            f0 = 4.0 * (1.56 * np.log(Re) - 3.0) ** -2
        else:
            f0 = (1.8 * np.log10(Re) - 1.5) ** -2
        f1 = 39.0 * Re ** -0.289
    b = 0.18 if variant == "1999" else 0.28
    inv_sqrt_f = (
        np.cos(p) / np.sqrt(b * np.tan(p) + 0.36 * np.sin(p) + f0 / np.cos(p))
        + (1.0 - np.cos(p)) / np.sqrt(3.8 * f1)
    )
    return inv_sqrt_f ** -2


def expected_Nu(Re, Pr, angle, variant):
    fd = darcy_friction(Re, angle, variant)
    return 0.122 * Pr ** (1.0 / 3.0) * (fd * Re**2 * np.sin(2.0 * np.radians(angle))) ** 0.374


def test_documented_example():
    # f0 = 0.050987, f1 = 4.3358, fd = 0.8807 at 45 deg
    # Nu = 0.122 * 0.7^(1/3) * (0.8807 * 2000^2 * sin 90)^0.374 = 30.43
    assert Nu_plate_Martin(Re=2000.0, Pr=0.7, chevron_angle=45.0) == pytest.approx(
        30.427601053757, rel=1e-9
    )


@pytest.mark.parametrize("variant", ["1999", "VDI"])
@pytest.mark.parametrize(
    "Re, Pr, angle",
    [
        (200.0, 5.0, 30.0),
        (500.0, 0.7, 45.0),
        (1500.0, 3.0, 60.0),
        (3000.0, 7.0, 10.0),
        (5000.0, 1.0, 45.0),
        (10000.0, 4.0, 80.0),
    ],
)
def test_matches_documented_equation(Re, Pr, angle, variant):
    # Nu = 0.122 * Pr^(1/3) * (fd * Re^2 * sin(2*angle))^0.374, fd as above
    expected = expected_Nu(Re, Pr, angle, variant)
    result = Nu_plate_Martin(Re=Re, Pr=Pr, chevron_angle=angle, variant=variant)
    assert result == pytest.approx(expected, rel=1e-9)


def test_default_variant_is_1999():
    # default must equal the 1999 equation value at Re=4000, Pr=2, 50 deg
    expected = expected_Nu(4000.0, 2.0, 50.0, "1999")
    assert Nu_plate_Martin(4000.0, 2.0, 50.0) == pytest.approx(expected, rel=1e-9)


@pytest.mark.parametrize("variant", ["1999", "VDI"])
def test_prandtl_one_third_power(variant):
    # friction does not depend on Pr, so Nu(Pr=8)/Nu(Pr=1) = 8^(1/3) = 2
    low = Nu_plate_Martin(1000.0, 1.0, 45.0, variant)
    high = Nu_plate_Martin(1000.0, 8.0, 45.0, variant)
    assert high / low == pytest.approx(2.0, rel=1e-12)


@pytest.mark.parametrize("Re", [500.0, 5000.0])
def test_vdi_slightly_higher_than_1999(Re):
    # VDI has b=0.28 rather than 0.18, giving a larger fd and so a larger Nu
    old = Nu_plate_Martin(Re, 1.0, 45.0, "1999")
    new = Nu_plate_Martin(Re, 1.0, 45.0, "VDI")
    assert old < new < 1.2 * old


# LOOKS WRONG: chevron_angle is allowed "between 0 and 90", but sin(2*phi) makes Nu go to zero at both ends; a narrower validity range (about 10 to 80 degrees) should be stated, since straight or fully transverse corrugations still transfer heat.

# NOT SETTLED: the viscosity correction gives only the power 1/6; should Nu be multiplied by (mu_bulk/mu_wall)^(1/6), or by the inverse ratio?
# NOT SETTLED: the hydraulic diameter used in Re and Nu is not defined here; is it 4*a/enlargement_factor or 2*a (a being the corrugation amplitude term, i.e. the plate gap over two)?

# WORDING: "increases the calculated heat transfer friction slightly" should read "increases the calculated heat transfer and friction slightly".
# WORDING: the 0.374 power is attributed to regression with the "Martin (1999)" friction factor, while reference [1], the source of the method, dates from 1996; the text should say how the two relate.
