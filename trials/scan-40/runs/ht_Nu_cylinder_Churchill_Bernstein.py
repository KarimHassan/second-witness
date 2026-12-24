import numpy as np
import pytest

from ht.conv_external import Nu_cylinder_Churchill_Bernstein


def test_documented_example():
    # sqrt(6071) = 77.9166; 0.7**(1/3) = 0.887904
    # 0.62*77.9166*0.887904 = 42.8931
    # [1 + (0.4/0.7)**(2/3)]**0.25 = 1.688613**0.25 = 1.139941
    # [1 + (6071/282000)**(5/8)]**0.8 = 1.090810**0.8 = 1.072011
    # 0.3 + 42.8931/1.139941*1.072011 = 40.637
    assert Nu_cylinder_Churchill_Bernstein(6071, 0.7) == pytest.approx(40.637, abs=2e-3)


def test_zero_reynolds_leaves_constant_term():
    # 0.3 + 0.62*0*... = 0.3
    assert Nu_cylinder_Churchill_Bernstein(0.0, 0.7) == pytest.approx(0.3, rel=1e-12)


def test_reference_reynolds_and_prandtl():
    # Pr = 0.4: [1 + 1]**0.25 = 2**0.25
    # Re = 282000: [1 + 1]**0.8 = 2**0.8
    # Nu = 0.3 + 0.62*sqrt(282000)*0.4**(1/3)*2**(0.8 - 0.25)
    expected = 0.3 + 0.62 * np.sqrt(282000.0) * np.cbrt(0.4) * 2.0**0.55
    assert Nu_cylinder_Churchill_Bernstein(282000.0, 0.4) == pytest.approx(expected, rel=1e-10)


def test_high_reynolds_number():
    # Re = 282000*256: (256)**(5/8) = 2**5 = 32, so bracket = 33**0.8
    # Pr = 3.2: (0.4/3.2)**(2/3) = (1/8)**(2/3) = 1/4, so denominator = 1.25**0.25
    # Nu = 0.3 + 0.62*sqrt(72192000)*3.2**(1/3)/1.25**0.25*33**0.8
    expected = 0.3 + 0.62 * np.sqrt(72192000.0) * np.cbrt(3.2) / 1.25**0.25 * 33.0**0.8
    assert Nu_cylinder_Churchill_Bernstein(72192000.0, 3.2) == pytest.approx(expected, rel=1e-10)


def test_low_reynolds_number():
    # Re = 282000/256 = 1101.5625: (1/256)**(5/8) = 1/32, so bracket = (33/32)**0.8
    # Pr = 25.6: (0.4/25.6)**(2/3) = (1/64)**(2/3) = 1/16, so denominator = (17/16)**0.25
    # Nu = 0.3 + 0.62*sqrt(1101.5625)*25.6**(1/3)/(17/16)**0.25*(33/32)**0.8
    expected = (0.3 + 0.62 * np.sqrt(1101.5625) * np.cbrt(25.6)
                / (17.0 / 16.0)**0.25 * (33.0 / 32.0)**0.8)
    assert Nu_cylinder_Churchill_Bernstein(1101.5625, 25.6) == pytest.approx(expected, rel=1e-10)


def test_unit_reynolds_liquid_metal():
    # Pr = 0.05: 0.4/0.05 = 8, 8**(2/3) = 4, so denominator = 5**0.25 = 1.495349
    # 0.05**(1/3) = 0.368403; 0.62*1*0.368403/1.495349 = 0.152748
    # (1/282000)**(5/8) = 3.92e-4; (1.000392)**0.8 = 1.000314
    # Nu = 0.3 + 0.152748*1.000314 = 0.452796
    assert Nu_cylinder_Churchill_Bernstein(1.0, 0.05) == pytest.approx(0.452796, abs=5e-6)


@pytest.mark.parametrize("Re", [2e4, 1e5, 4e5])
def test_intermediate_range_uses_documented_exponents(Re):
    # Pr = 3.2: denominator = (1 + 1/4)**0.25 = 1.25**0.25
    # Nu = 0.3 + 0.62*sqrt(Re)*3.2**(1/3)/1.25**0.25*[1 + (Re/282000)**0.625]**0.8
    expected = (0.3 + 0.62 * np.sqrt(Re) * np.cbrt(3.2) / 1.25**0.25
                * (1.0 + (Re / 282000.0)**0.625)**0.8)
    assert Nu_cylinder_Churchill_Bernstein(Re, 3.2) == pytest.approx(expected, rel=1e-10)
