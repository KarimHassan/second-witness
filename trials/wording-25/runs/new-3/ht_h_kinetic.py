import numpy as np
import pytest

from ht.condensation import h_kinetic

# Equation: h = (2f/(2-f)) * sqrt(M/(2*pi*R*T)) * (Hvap^2 * P * M/(R*T^2))
# with M = MW/1000 [kg/mol] and R = 8.314462618 J/mol/K.
# This agrees with the Hertz-Knudsen-Schrage flux combined with
# Clausius-Clapeyron: dP/dT = Hvap*M*P/(R*T^2).

REL = 1e-4  # allows for rounding in the hand arithmetic

# Base case: saturated water at atmospheric pressure
WATER = dict(T=373.15, P=101325.0, MW=18.015, Hvap=2.257e6)


def test_docstring_example():
    # sqrt(0.01802/(2*pi*R*300)) = 1.072283e-3
    # 2441674^2*1e5*0.01802/(R*300^2) = 1.435666e10
    # 2 * 1.072283e-3 * 1.435666e10 = 3.07888e7
    assert h_kinetic(300, 1e5, 18.02, 2441674) == pytest.approx(30788829.9, rel=REL)


def test_saturated_water_default_f():
    # sqrt(0.018015/(2*pi*R*373.15)) = 9.61321e-4
    # 2.257e6^2*101325*0.018015/(R*373.15^2) = 8.031801e9
    # 2 * 9.61321e-4 * 8.031801e9 = 1.544228e7
    assert h_kinetic(**WATER) == pytest.approx(1.544228e7, rel=REL)


def test_saturated_ethanol():
    # sqrt(0.04607/(2*pi*R*351.4)) = 1.584168e-3
    # 8.46e5^2*101325*0.04607/(R*351.4^2) = 3.254152e9
    # 2 * 1.584168e-3 * 3.254152e9 = 1.031025e7
    result = h_kinetic(T=351.4, P=101325.0, MW=46.07, Hvap=8.46e5)
    assert result == pytest.approx(1.031025e7, rel=REL)


def test_default_f_is_one():
    assert h_kinetic(**WATER) == pytest.approx(h_kinetic(f=1.0, **WATER), rel=1e-12)


def test_f_0_9():
    # 2*0.9/(2-0.9) = 1.636364
    # 1.636364 * 7.721138e6 = 1.263459e7
    assert h_kinetic(f=0.9, **WATER) == pytest.approx(1.263459e7, rel=REL)


def test_f_0_5():
    # 2*0.5/(2-0.5) = 2/3
    # (2/3) * 7.721138e6 = 5.147425e6
    assert h_kinetic(f=0.5, **WATER) == pytest.approx(5.147425e6, rel=REL)


def test_f_two_thirds_gives_unit_prefactor():
    # (4/3)/(2-2/3) = 1, so h = 9.61321e-4 * 8.031801e9 = 7.721138e6
    assert h_kinetic(f=2.0/3.0, **WATER) == pytest.approx(7.721138e6, rel=REL)


def test_linear_in_pressure():
    args = dict(WATER, P=2*WATER["P"])
    # h is proportional to P^1, so the ratio is 2
    assert h_kinetic(**args) / h_kinetic(**WATER) == pytest.approx(2.0, rel=1e-10)


def test_quadratic_in_heat_of_vaporization():
    args = dict(WATER, Hvap=3*WATER["Hvap"])
    # h is proportional to Hvap^2, so the ratio is 3^2 = 9
    assert h_kinetic(**args) / h_kinetic(**WATER) == pytest.approx(9.0, rel=1e-10)


def test_molecular_weight_power():
    args = dict(WATER, MW=4*WATER["MW"])
    # h is proportional to MW^0.5 * MW = MW^1.5, so the ratio is 4^1.5 = 8
    assert h_kinetic(**args) / h_kinetic(**WATER) == pytest.approx(8.0, rel=1e-10)


def test_temperature_power():
    args = dict(WATER, T=4*WATER["T"])
    # h is proportional to T^-0.5 * T^-2 = T^-2.5, so the ratio is 4^-2.5 = 1/32
    assert h_kinetic(**args) / h_kinetic(**WATER) == pytest.approx(1.0/32.0, rel=1e-10)


def test_result_is_positive_and_finite():
    result = h_kinetic(**WATER)
    assert np.isfinite(result)
    assert result > 0


# LOOKS WRONG: the example describes water vapor at 1 bar and 300 K with Hvap = 2441674 J/kg, but I would expect a saturated state (about 373 K and 2.26e6 J/kg at 1 bar, or about 3.5 kPa at 300 K), because water at 1 bar and 300 K is subcooled liquid and Hvap is documented as the value at P.
# LOOKS WRONG: the summary limits the coefficient to condensation inside a vertical tube or tube bundle, but I would expect a general interfacial resistance, because no geometry or orientation enters the equation.

# WORDING: reference [3] is listed but never cited in the text, so it should be cited where it applies or removed.
