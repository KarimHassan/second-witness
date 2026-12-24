import numpy as np
import pytest

from ht.condensation import h_kinetic

# Molar gas constant, J/mol/K (CODATA 2018). rel=1e-5 allows for older values of R.
R = 8.314462618
REL = 1e-5


def test_water_300K_from_equation():
    # M = 18.02/1000 = 0.01802 kg/mol; 2f/(2-f) = 2
    # sqrt(0.01802/(2*pi*R*300)) = sqrt(0.01802/15672.39) = 1.072283e-3 s/m
    # 2441674**2*1e5*0.01802/(R*300**2) = 1.074311e16/748301.6 = 1.435666e10
    # h = 2*1.072283e-3*1.435666e10 = 3.07888e7 W/m^2/K
    expected = (2.0 * np.sqrt(0.01802 / (2 * np.pi * R * 300.0))
                * (2441674.0**2 * 1e5 * 0.01802 / (R * 300.0**2)))
    assert h_kinetic(300.0, 1e5, 18.02, 2441674.0) == pytest.approx(expected, rel=REL)


def test_docstring_example_value():
    # Documented result 30788829.908851154; hand value from the equation is
    # about 3.07888e7 (see test above), differing only through the value of R
    assert h_kinetic(300, 1E5, 18.02, 2441674) == pytest.approx(30788829.908851154, rel=REL)


def test_steam_at_atmospheric_saturation():
    # sqrt(0.018015/(2*pi*R*373.15)) = sqrt(0.018015/19493.8) = 9.61321e-4
    # 2256400**2*101325*0.018015/(R*373.15**2) = 9.29358e15/1157713 = 8.02753e9
    # h = 2*9.61321e-4*8.02753e9 = 1.54341e7
    expected = (2.0 * np.sqrt(0.018015 / (2 * np.pi * R * 373.15))
                * (2256400.0**2 * 101325.0 * 0.018015 / (R * 373.15**2)))
    result = h_kinetic(373.15, 101325.0, 18.015, 2256400.0)
    assert result == pytest.approx(expected, rel=REL)


def test_ammonia_with_correction_factor():
    # 2f/(2-f) = 1.6/1.2 = 1.333333
    # sqrt(0.017031/(2*pi*R*250)) = sqrt(0.017031/13060.33) = 1.141939e-3
    # 1369000**2*165000*0.017031/(R*250**2) = 5.26661e15/519653.9 = 1.013484e10
    # h = 1.333333*1.141939e-3*1.013484e10 = 1.54312e7
    expected = ((1.6 / 1.2) * np.sqrt(0.017031 / (2 * np.pi * R * 250.0))
                * (1369000.0**2 * 165000.0 * 0.017031 / (R * 250.0**2)))
    result = h_kinetic(250.0, 165000.0, 17.031, 1369000.0, f=0.8)
    assert result == pytest.approx(expected, rel=REL)


def test_default_f_is_one():
    # f defaults to 1.0 according to the signature
    args = (350.0, 4e4, 46.07, 9e5)
    assert h_kinetic(*args) == pytest.approx(h_kinetic(*args, f=1.0), rel=1e-12)


@pytest.mark.parametrize("f, ratio", [
    (0.5, 1.0 / 3.0),   # (1.0/1.5)/2 = 1/3
    (0.1, 1.0 / 19.0),  # (0.2/1.9)/2 = 1/19
    (0.8, 2.0 / 3.0),   # (1.6/1.2)/2 = 2/3
])
def test_correction_factor_dependence(f, ratio):
    args = (320.0, 2e4, 18.015, 2.39e6)
    result = h_kinetic(*args, f=f) / h_kinetic(*args, f=1.0)
    assert result == pytest.approx(ratio, rel=1e-10)


def test_linear_in_pressure():
    # h is proportional to P, so tripling P gives 3
    ratio = h_kinetic(300.0, 3e4, 18.015, 2.4e6) / h_kinetic(300.0, 1e4, 18.015, 2.4e6)
    assert ratio == pytest.approx(3.0, rel=1e-10)


def test_quadratic_in_heat_of_vaporization():
    # h is proportional to Hvap**2, so doubling Hvap gives 4
    ratio = h_kinetic(300.0, 1e4, 18.015, 2e6) / h_kinetic(300.0, 1e4, 18.015, 1e6)
    assert ratio == pytest.approx(4.0, rel=1e-10)


def test_molecular_weight_dependence():
    # h is proportional to MW**0.5 * MW = MW**1.5, so 4**1.5 = 8
    ratio = h_kinetic(300.0, 1e4, 80.0, 5e5) / h_kinetic(300.0, 1e4, 20.0, 5e5)
    assert ratio == pytest.approx(8.0, rel=1e-10)


def test_temperature_dependence():
    # h is proportional to T**-0.5 * T**-2 = T**-2.5, so 4**-2.5 = 1/32
    ratio = h_kinetic(800.0, 1e4, 50.0, 5e5) / h_kinetic(200.0, 1e4, 50.0, 5e5)
    assert ratio == pytest.approx(1.0 / 32.0, rel=1e-10)


# LOOKS WRONG: the example pairs "Water at 1 bar and 300 K" with Hvap = 2441674 J/kg "at P", but I would expect about 2.26e6 J/kg at 1 bar, or a saturation pressure near 3.5 kPa at 300 K, because water at 1 bar and 300 K is liquid and the given Hvap corresponds to a temperature near 300 K rather than to 1 bar.
