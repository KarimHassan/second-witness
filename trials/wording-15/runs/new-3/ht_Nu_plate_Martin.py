import numpy as np
import pytest

from ht.conv_plate import Nu_plate_Martin


def darcy_friction(Re, angle, variant):
    """Martin friction factor, converted to the Darcy basis."""
    phi = np.radians(angle)
    if variant == "1999":
        # Martin (1999), written on the Fanning basis; Darcy = 4 * Fanning
        if Re < 2000:
            f0 = 16.0 / Re
            f1 = 149.0 / Re + 0.9625
        else:
            f0 = (1.56 * np.log(Re) - 3.0) ** -2
            f1 = 9.75 * Re ** -0.289
        b, c, factor = 0.045, 0.09, 4.0
    else:
        # VDI Heat Atlas 2E, written on the Darcy basis
        if Re < 2000:
            f0 = 64.0 / Re
            f1 = 597.0 / Re + 3.85
        else:
            f0 = (1.8 * np.log10(Re) - 1.5) ** -2
            f1 = 39.0 * Re ** -0.289
        b, c, factor = 0.28, 0.36, 1.0
    inv_sqrt_f = (
        np.cos(phi) / np.sqrt(b * np.tan(phi) + c * np.sin(phi) + f0 / np.cos(phi))
        + (1.0 - np.cos(phi)) / np.sqrt(3.8 * f1)
    )
    return factor / inv_sqrt_f ** 2


def expected_Nu(Re, Pr, angle, variant):
    fd = darcy_friction(Re, angle, variant)
    # Nu = 0.122 Pr^(1/3) [fd Re^2 sin(2 phi)]^0.374
    return 0.122 * np.cbrt(Pr) * (fd * Re ** 2 * np.sin(2.0 * np.radians(angle))) ** 0.374


def test_documented_example():
    # fd = 0.88073; fd*2000^2*sin(90 deg) = 3.5229e6; ^0.374 = 280.89
    # 0.122 * 0.7^(1/3) * 280.89 = 30.427
    result = Nu_plate_Martin(Re=2000.0, Pr=0.7, chevron_angle=45.0)
    assert result == pytest.approx(30.427601053757, rel=1e-10)


def test_hand_calculation_laminar_1999():
    # f0 = 16/1000 = 0.016; f1 = 149/1000 + 0.9625 = 1.1115
    # 1/sqrt(f_Fanning) = 1.951673 + 0.142516 = 2.094189
    # fd = 4/2.094189^2 = 0.912070; fd*Re^2*sin(90 deg) = 912070
    # 912070^0.374 = 169.454; 0.122 * 5^(1/3) = 0.208617
    # Nu = 0.208617 * 169.454 = 35.351
    result = Nu_plate_Martin(Re=1000.0, Pr=5.0, chevron_angle=45.0)
    assert result == pytest.approx(35.351, rel=1e-4)


def test_hand_calculation_turbulent_VDI():
    # f0 = (1.8*log10(2000) - 1.5)^-2 = 0.050684; f1 = 39*2000^-0.289 = 4.33579
    # 1/sqrt(fd) = 0.908163 + 0.072158 = 0.980321; fd = 1.040551
    # fd*2000^2 = 4.16220e6; ^0.374 = 298.970
    # Nu = 0.122 * 0.7^(1/3) * 298.970 = 32.386
    result = Nu_plate_Martin(Re=2000.0, Pr=0.7, chevron_angle=45.0, variant="VDI")
    assert result == pytest.approx(32.386, rel=2e-4)


@pytest.mark.parametrize("variant", ["1999", "VDI"])
@pytest.mark.parametrize("Re", [200.0, 1000.0, 1999.0, 2001.0, 5000.0, 10000.0])
@pytest.mark.parametrize("angle", [10.0, 30.0, 45.0, 60.0, 80.0])
def test_matches_documented_equation(Re, angle, variant):
    # expected: 0.122 * Pr^(1/3) * (fd * Re^2 * sin(2 phi))^0.374, see helper
    result = Nu_plate_Martin(Re=Re, Pr=3.0, chevron_angle=angle, variant=variant)
    assert result == pytest.approx(expected_Nu(Re, 3.0, angle, variant), rel=1e-9)


def test_default_variant_is_1999():
    # the signature gives variant='1999'
    default = Nu_plate_Martin(Re=5000.0, Pr=4.0, chevron_angle=30.0)
    explicit = Nu_plate_Martin(Re=5000.0, Pr=4.0, chevron_angle=30.0, variant="1999")
    assert default == pytest.approx(explicit, rel=1e-14)


@pytest.mark.parametrize("variant", ["1999", "VDI"])
def test_prandtl_exponent_is_one_third(variant):
    # friction factor does not depend on Pr, so Nu(8)/Nu(1) = 8^(1/3) = 2
    low = Nu_plate_Martin(Re=3000.0, Pr=1.0, chevron_angle=50.0, variant=variant)
    high = Nu_plate_Martin(Re=3000.0, Pr=8.0, chevron_angle=50.0, variant=variant)
    assert high / low == pytest.approx(2.0, rel=1e-12)


# LOOKS WRONG: chevron_angle is stated as valid between 0 and 90, I would expect a narrower usable range or a warning about the ends, because sin(2*phi) in the documented equation drives Nu to zero at both 0 and 90 degrees, although a flowing channel still transfers heat.

# NOT SETTLED: the hydraulic diameter behind Re and Nu is not defined here; should Dh include the surface enhancement factor (4a/phi_enh) or be twice the plate gap (4a), where a is the corrugation amplitude?

# WORDING: "increases the calculated heat transfer friction slightly", it should read "increases the calculated friction factor, and so the heat transfer, slightly".
