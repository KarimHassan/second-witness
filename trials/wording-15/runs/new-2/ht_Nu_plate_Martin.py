import numpy as np
import pytest

from ht.conv_plate import Nu_plate_Martin


def friction_darcy(Re, angle, variant):
    """Martin's Darcy friction factor for chevron plates.

    1/sqrt(f) = cos(phi)/sqrt(b*tan(phi) + c*sin(phi) + f0/cos(phi))
                + (1 - cos(phi))/sqrt(3.8*f1)
    b = 0.18 (1999) or 0.28 (VDI), c = 0.36
    Re < 2000:  f0 = 64/Re, f1 = 597/Re + 3.85
    Re >= 2000: f0 = (1.8*log10(Re) - 1.5)**-2, f1 = 39/Re**0.289
    """
    phi = np.radians(angle)
    b = {'1999': 0.18, 'VDI': 0.28}[variant]
    if Re < 2000:
        f0 = 64.0/Re
        f1 = 597.0/Re + 3.85
    else:
        f0 = (1.8*np.log10(Re) - 1.5)**-2
        f1 = 39.0/Re**0.289
    inv_sqrt_f = (np.cos(phi)/np.sqrt(b*np.tan(phi) + 0.36*np.sin(phi) + f0/np.cos(phi))
                  + (1.0 - np.cos(phi))/np.sqrt(3.8*f1))
    return inv_sqrt_f**-2


def expected_Nu(Re, Pr, angle, variant):
    # Nu = 0.122*Pr^(1/3)*(f_d*Re^2*sin(2*phi))^0.374
    f = friction_darcy(Re, angle, variant)
    return 0.122*Pr**(1.0/3.0)*(f*Re**2*np.sin(2.0*np.radians(angle)))**0.374


def test_documented_example():
    # Re=2000, phi=45: f0 ~ 0.05098, f1 = 4.3358, f_d = 0.88073
    # f_d*Re^2*sin(90) = 3.5229e6; ^0.374 = 280.89
    # 0.122 * 0.7^(1/3) * 280.89 = 30.428
    result = Nu_plate_Martin(Re=2000.0, Pr=0.7, chevron_angle=45.0)
    assert result == pytest.approx(30.427601053757, rel=1e-9)


def test_laminar_1999_hand_value():
    # f0 = 64/200 = 0.32; f1 = 597/200 + 3.85 = 6.835
    # term1 = 0.707107/sqrt(0.18 + 0.254558 + 0.452548) = 0.750753
    # term2 = 0.292893/sqrt(3.8*6.835) = 0.057471
    # f_d = 0.808224^-2 = 1.53086; f_d*Re^2 = 61234; ^0.374 = 61.71
    # Nu = 0.122 * 5^(1/3) * 61.71 = 12.87
    result = Nu_plate_Martin(Re=200.0, Pr=5.0, chevron_angle=45.0, variant='1999')
    assert result == pytest.approx(12.873, rel=5e-4)


def test_laminar_VDI_hand_value():
    # term1 = 0.707107/sqrt(0.28 + 0.254558 + 0.452548) = 0.711710
    # f_d = (0.711710 + 0.057471)^-2 = 1.69022
    # Nu = 12.873 * (1.69022/1.53086)^0.374 = 13.359
    result = Nu_plate_Martin(Re=200.0, Pr=5.0, chevron_angle=45.0, variant='VDI')
    assert result == pytest.approx(13.359, rel=5e-4)


def test_turbulent_VDI_hand_value():
    # f0 = (1.8*log10(2000) - 1.5)^-2 = 0.050684
    # term1 = 0.707107/sqrt(0.28 + 0.254558 + 0.071678) = 0.908163
    # f_d = (0.908163 + 0.072158)^-2 = 1.040551
    # Nu = 30.4276 * (1.040551/0.880730)^0.374 = 32.386
    result = Nu_plate_Martin(Re=2000.0, Pr=0.7, chevron_angle=45.0, variant='VDI')
    assert result == pytest.approx(32.386, rel=5e-4)


@pytest.mark.parametrize("variant", ['1999', 'VDI'])
@pytest.mark.parametrize("angle", [10.0, 30.0, 45.0, 60.0, 75.0, 80.0])
@pytest.mark.parametrize("Re", [200.0, 800.0, 1900.0])
def test_laminar_matches_equation(Re, angle, variant):
    # 0.122*3^(1/3)*(f_d*Re^2*sin(2*phi))^0.374, f_d from friction_darcy
    result = Nu_plate_Martin(Re, 3.0, angle, variant=variant)
    assert result == pytest.approx(expected_Nu(Re, 3.0, angle, variant), rel=1e-9)


@pytest.mark.parametrize("variant", ['1999', 'VDI'])
@pytest.mark.parametrize("angle", [10.0, 30.0, 45.0, 60.0, 75.0, 80.0])
@pytest.mark.parametrize("Re", [2100.0, 5000.0, 10000.0])
def test_turbulent_matches_equation(Re, angle, variant):
    # Same equation. The tolerance allows for the rounded form of f0:
    # 1.8*log10(Re) - 1.5 versus (1.56*ln(Re) - 3)/2
    result = Nu_plate_Martin(Re, 3.0, angle, variant=variant)
    assert result == pytest.approx(expected_Nu(Re, 3.0, angle, variant), rel=1e-3)


@pytest.mark.parametrize("Re", [500.0, 5000.0])
def test_default_variant_is_1999(Re):
    # The signature gives variant='1999'
    assert Nu_plate_Martin(Re, 4.0, 50.0) == pytest.approx(
        Nu_plate_Martin(Re, 4.0, 50.0, variant='1999'), rel=1e-12)


@pytest.mark.parametrize("variant", ['1999', 'VDI'])
@pytest.mark.parametrize("Re", [500.0, 5000.0])
def test_prandtl_one_third_power(Re, variant):
    # Nu(Pr=8)/Nu(Pr=1) = 8^(1/3) = 2
    low = Nu_plate_Martin(Re, 1.0, 45.0, variant=variant)
    high = Nu_plate_Martin(Re, 8.0, 45.0, variant=variant)
    assert high/low == pytest.approx(2.0, rel=1e-12)


@pytest.mark.parametrize("angle", [20.0, 45.0, 70.0])
@pytest.mark.parametrize("Re", [500.0, 5000.0])
def test_VDI_exceeds_1999(Re, angle):
    # b rises from 0.18 to 0.28, so f_d and therefore Nu increase
    assert (Nu_plate_Martin(Re, 1.0, angle, variant='VDI')
            > Nu_plate_Martin(Re, 1.0, angle, variant='1999'))


@pytest.mark.parametrize("variant", ['1999', 'VDI'])
def test_increases_with_Re_within_each_regime(variant):
    # f_d*Re^2 rises with Re in both the laminar and turbulent branches
    for Res in (np.linspace(200.0, 1999.0, 20), np.linspace(2000.0, 10000.0, 20)):
        values = [Nu_plate_Martin(float(Re), 1.0, 45.0, variant=variant) for Re in Res]
        assert np.all(np.diff(values) > 0)


# LOOKS WRONG: chevron_angle is stated as valid from 0 to 90 degrees, but I would expect a narrower interior range, because sin(2*phi) makes the documented equation give Nu = 0 at both ends although a real channel still transfers heat.

# WORDING: "increases the calculated heat transfer friction slightly", and the correction is "increases the calculated friction factor, and so the heat transfer, slightly".
