import numpy as np
import pytest

from ht.conv_internal import turbulent_Petukhov_Kirillov_Popov as nu_pkp

# Nu = (fd/8)*Re*Pr / (C + 12.7*(fd/8)**0.5*(Pr**(2/3) - 1))
# C  = 1.07 + 900/Re - 0.63/(1 + 10*Pr)


def test_documented_example():
    # fd/8 = 0.0023125; numerator = 0.0023125*1e5*1.2 = 277.5
    # C = 1.07 + 0.009 - 0.63/13 = 1.0305385
    # 12.7*0.0023125**0.5*(1.2**(2/3) - 1) = 12.7*0.0480885*0.1292432 = 0.0789319
    # Nu = 277.5/1.1094704 = 250.119
    result = nu_pkp(Re=1e5, Pr=1.2, fd=0.0185)
    assert result == pytest.approx(250.11935088905105, rel=1e-10)


def test_unit_prandtl_removes_second_denominator_term():
    # fd/8 = 0.004; numerator = 0.004*1e4*1 = 40
    # C = 1.07 + 0.09 - 0.63/11 = 12.13/11
    # Nu = 40/(12.13/11) = 440/12.13
    result = nu_pkp(Re=1e4, Pr=1.0, fd=0.032)
    assert result == pytest.approx(440 / 12.13, rel=1e-12)


def test_prandtl_eight():
    # Pr**(2/3) = 4; fd/8 = 0.0025; sqrt = 0.05
    # numerator = 0.0025*1e5*8 = 2000
    # C = 1.07 + 0.009 - 0.63/81
    # denominator = C + 12.7*0.05*3 = C + 1.905
    expected = 2000 / (1.079 - 0.63 / 81 + 1.905)
    assert nu_pkp(Re=1e5, Pr=8.0, fd=0.02) == pytest.approx(expected, rel=1e-12)


def test_prandtl_twenty_seven():
    # Pr**(2/3) = 9; fd/8 = 0.0064; sqrt = 0.08
    # numerator = 0.0064*5e4*27 = 8640
    # C = 1.07 + 0.018 - 0.63/271
    # denominator = C + 12.7*0.08*8 = C + 8.128
    expected = 8640 / (1.088 - 0.63 / 271 + 8.128)
    assert nu_pkp(Re=5e4, Pr=27.0, fd=0.0512) == pytest.approx(expected, rel=1e-12)


def test_prandtl_below_one():
    # Pr = 0.8**3 = 0.512, so Pr**(2/3) = 0.64
    # fd/8 = 0.0036; sqrt = 0.06; numerator = 0.0036*2e4*0.512 = 36.864
    # C = 1.07 + 0.045 - 0.63/6.12
    # denominator = C + 12.7*0.06*(-0.36) = C - 0.27432
    expected = 36.864 / (1.115 - 0.63 / 6.12 - 0.27432)
    assert nu_pkp(Re=2e4, Pr=0.512, fd=0.0288) == pytest.approx(expected, rel=1e-12)


def test_lower_reynolds_limit():
    # Pr**(2/3) = 100; fd/8 = 0.005; numerator = 0.005*4000*1000 = 20000
    # C = 1.07 + 0.225 - 0.63/10001
    # denominator = C + 12.7*sqrt(0.005)*99
    expected = 20000 / (1.295 - 0.63 / 10001 + 12.7 * np.sqrt(0.005) * 99)
    assert nu_pkp(Re=4000, Pr=1000.0, fd=0.04) == pytest.approx(expected, rel=1e-12)


def test_upper_limits():
    # Pr**(2/3) = 1e4; fd/8 = 0.001; numerator = 0.001*5e6*1e6 = 5e9
    # C = 1.07 + 0.00018 - 0.63/10000001
    # denominator = C + 12.7*sqrt(0.001)*9999
    expected = 5e9 / (1.07018 - 0.63 / 10000001 + 12.7 * np.sqrt(0.001) * 9999)
    assert nu_pkp(Re=5e6, Pr=1e6, fd=0.008) == pytest.approx(expected, rel=1e-12)


# NOT SETTLED: From memory, C = 1.07 + 900/Re - 0.63/(1+10Pr) is Petukhov's 1970 review form, while the cited 1963 Petukhov-Popov work uses other coefficients (1 + 3.4f and 11.7 + 1.8/Pr^(1/3), f Darcy) and 1958 Petukhov-Kirillov a constant 1.07; which source and form is intended?
