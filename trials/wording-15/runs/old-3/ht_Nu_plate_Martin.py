import numpy as np
import pytest

from ht.conv_plate import Nu_plate_Martin

# The documentation gives the Nusselt equation but not the friction factor.
# The Darcy friction factor below is Martin's, recalled from the cited works:
#   1/sqrt(f) = cos(phi)/sqrt(b*tan(phi) + c*sin(phi) + f0/cos(phi))
#               + (1 - cos(phi))/sqrt(a*f1)
#   a = 3.8, c = 0.36, b = 0.18 (1999) or 0.28 (VDI)
#   Re < 2000:  f0 = 64/Re,                       f1 = 597/Re + 3.85
#   Re >= 2000: f0 = (1.8*log10(Re) - 1.5)**-2,   f1 = 39/Re**0.289
# The documented example agrees with the 1999 turbulent form (hand check).


def expected_nu(Re, Pr, angle, b):
    phi = np.radians(angle)
    if Re < 2000:
        f0 = 64.0 / Re
        f1 = 597.0 / Re + 3.85
    else:
        f0 = (1.8 * np.log10(Re) - 1.5) ** -2
        f1 = 39.0 / Re**0.289
    inv_sqrt_f = (
        np.cos(phi) / np.sqrt(b * np.tan(phi) + 0.36 * np.sin(phi) + f0 / np.cos(phi))
        + (1.0 - np.cos(phi)) / np.sqrt(3.8 * f1)
    )
    fd = inv_sqrt_f**-2
    return 0.122 * Pr ** (1.0 / 3.0) * (fd * Re**2 * np.sin(2.0 * phi)) ** 0.374


def test_documented_example():
    # f0 = 0.050684, f1 = 4.3358, fd = 0.88004
    # 0.122 * 0.7**(1/3) * (0.88004 * 2000**2 * sin(90))**0.374 = 30.43
    result = Nu_plate_Martin(Re=2000.0, Pr=0.7, chevron_angle=45.0)
    assert result == pytest.approx(30.427601053757, rel=1e-10)


def test_laminar_1999():
    # f0 = 0.128, f1 = 5.044, fd = 1.0669
    # 0.122 * 5**(1/3) * (1.0669 * 500**2 * 1)**0.374 = 22.32
    result = Nu_plate_Martin(Re=500.0, Pr=5.0, chevron_angle=45.0, variant='1999')
    assert result == pytest.approx(expected_nu(500.0, 5.0, 45.0, 0.18), rel=1e-9)
    assert result == pytest.approx(22.32, rel=1e-3)


def test_turbulent_1999():
    # f0 = 0.032753, f1 = 2.9045, fd = 1.7643
    # 0.122 * 1 * (1.7643 * 8000**2 * sin(120))**0.374 = 118.8
    result = Nu_plate_Martin(Re=8000.0, Pr=1.0, chevron_angle=60.0, variant='1999')
    assert result == pytest.approx(expected_nu(8000.0, 1.0, 60.0, 0.18), rel=1e-9)
    assert result == pytest.approx(118.8, rel=1e-3)


def test_laminar_VDI():
    # f0 = 0.128, f1 = 5.044, fd = 1.2269
    # 0.122 * 5**(1/3) * (1.2269 * 500**2 * 1)**0.374 = 23.52
    result = Nu_plate_Martin(Re=500.0, Pr=5.0, chevron_angle=45.0, variant='VDI')
    assert result == pytest.approx(expected_nu(500.0, 5.0, 45.0, 0.28), rel=1e-9)
    assert result == pytest.approx(23.52, rel=1e-3)


def test_turbulent_VDI():
    # f0 = 0.032753, f1 = 2.9045, fd = 2.1067
    # 0.122 * 1 * (2.1067 * 8000**2 * sin(120))**0.374 = 126.9
    result = Nu_plate_Martin(Re=8000.0, Pr=1.0, chevron_angle=60.0, variant='VDI')
    assert result == pytest.approx(expected_nu(8000.0, 1.0, 60.0, 0.28), rel=1e-9)
    assert result == pytest.approx(126.9, rel=1e-3)


@pytest.mark.parametrize("Re", [200.0, 1500.0, 3000.0, 10000.0])
@pytest.mark.parametrize("angle", [10.0, 30.0, 65.0, 80.0])
@pytest.mark.parametrize("variant, b", [('1999', 0.18), ('VDI', 0.28)])
def test_range_of_inputs(Re, angle, variant, b):
    # 0.122 * 3**(1/3) * (fd * Re**2 * sin(2*angle))**0.374, fd as above
    result = Nu_plate_Martin(Re=Re, Pr=3.0, chevron_angle=angle, variant=variant)
    assert result == pytest.approx(expected_nu(Re, 3.0, angle, b), rel=1e-9)


def test_default_variant_is_1999():
    # same arithmetic as test_laminar_1999: 22.32
    result = Nu_plate_Martin(Re=500.0, Pr=5.0, chevron_angle=45.0)
    assert result == pytest.approx(expected_nu(500.0, 5.0, 45.0, 0.18), rel=1e-9)


def test_prandtl_exponent():
    # Friction does not depend on Pr, so Nu(Pr=8)/Nu(Pr=1) = 8**(1/3) = 2
    high = Nu_plate_Martin(Re=4000.0, Pr=8.0, chevron_angle=50.0)
    low = Nu_plate_Martin(Re=4000.0, Pr=1.0, chevron_angle=50.0)
    assert high / low == pytest.approx(2.0, rel=1e-12)
