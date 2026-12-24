import numpy as np
import pytest

from ht.boiling_nucleic import Stephan_Abdelsalam

G = 9.80665  # standard gravity, m/s^2

FLUID = dict(rhol=567.0, rhog=18.09, mul=156e-6, kl=0.086, Cpl=2730.0,
             Hvap=272e3, sigma=0.0082, Tsat=437.5)


def groups(angle, q, kw=401.0, rhow=8960.0, Cpw=384.0):
    f = FLUID
    # D = 0.0146*angle*sqrt(2*sigma/(g*(rhol - rhog))), angle in degrees
    d = 0.0146*angle*np.sqrt(2*f["sigma"]/(G*(f["rhol"] - f["rhog"])))
    # thermal diffusivity alpha = k/(rho*Cp)
    a = f["kl"]/(f["rhol"]*f["Cpl"])
    X = {
        1: q*d/(f["kl"]*f["Tsat"]),
        2: a**2*f["rhol"]/(f["sigma"]*d),
        3: f["Cpl"]*f["Tsat"]*d**2/a**2,
        4: f["Hvap"]*d**2/a**2,
        5: f["rhog"]/f["rhol"],
        6: f["Cpl"]*f["mul"]/f["kl"],
        7: rhow*Cpw*kw/(f["rhol"]*f["Cpl"]*f["kl"]),
        8: (f["rhol"] - f["rhog"])/f["rhol"],
    }
    return X, f["kl"]/d


def expected_h(correlation, angle, q, **wall):
    X, k_d = groups(angle, q, **wall)
    if correlation == "general":
        # X4 (not X3) takes the 0.371 exponent: this reproduces the documented example
        return 0.23*X[1]**0.674*X[2]**0.35*X[4]**0.371*X[5]**0.297*X[8]**-1.73*k_d
    if correlation == "water":
        return 0.246e7*X[1]**0.673*X[4]**-1.58*X[3]**1.26*X[8]**5.22*k_d
    if correlation == "hydrocarbon":
        return 0.0546*X[5]**0.335*X[1]**0.67*X[8]**-4.33*X[4]**0.248*k_d
    if correlation == "cryogenic":
        return (4.82*X[1]**0.624*X[7]**0.117*X[3]**0.374*X[4]**-0.329
                * X[5]**0.257*k_d)
    return 207*X[1]**0.745*X[5]**0.581*X[6]**0.533*k_d


CASES = ["general", "water", "hydrocarbon", "cryogenic", "refrigerant"]


def test_documented_example():
    # Db = 0.0146*35*sqrt(2*0.0082/(9.80665*548.91)) = 8.919e-4 m
    # q = 26722.44*16.2 = 4.329e5; X1 = 10.262; X2 = 2.393e-7
    # X4 = 7.010e13; X5 = 0.031905; X8 = 0.968095; k/Db = 96.42
    # ln h = ln(0.23) + 0.674 ln X1 + 0.35 ln X2 + 0.371 ln X4
    #        + 0.297 ln X5 - 1.73 ln X8 + ln(96.42) = 10.1933 -> h = 26722
    h = Stephan_Abdelsalam(Te=16.2, angle=35, **FLUID)
    assert h == pytest.approx(26722.441071108373, rel=1e-3)


@pytest.mark.parametrize("correlation", CASES)
@pytest.mark.parametrize("q", [1e4, 2e5])
def test_heat_flux_form_with_explicit_angle(correlation, q):
    h = Stephan_Abdelsalam(q=q, angle=40, correlation=correlation, **FLUID)
    # documented power law evaluated at angle = 40 deg and the given q
    assert h == pytest.approx(expected_h(correlation, 40, q), rel=1e-3)


@pytest.mark.parametrize("correlation", CASES)
def test_excess_temperature_form_satisfies_q_equals_h_Te(correlation):
    Te = 10.0
    h = Stephan_Abdelsalam(Te=Te, angle=40, correlation=correlation, **FLUID)
    # q = h*Te, so h must equal the correlation evaluated at q = h*10
    assert h == pytest.approx(expected_h(correlation, 40, h*Te), rel=1e-3)


@pytest.mark.parametrize("correlation, angle", [
    ("water", 45.0),
    ("hydrocarbon", 35.0),
    ("cryogenic", 1.0),
    ("refrigerant", 35.0),
])
def test_default_contact_angle_from_paper(correlation, angle):
    h = Stephan_Abdelsalam(q=5e4, correlation=correlation, **FLUID)
    # Stephan & Abdelsalam contact angles: water 45, cryogenic 1,
    # hydrocarbons and refrigerants 35 degrees
    assert h == pytest.approx(expected_h(correlation, angle, 5e4), rel=1e-3)


def test_cryogenic_default_wall_is_copper_in_si_units():
    h = Stephan_Abdelsalam(q=5e4, angle=1, correlation="cryogenic", **FLUID)
    # copper: rho = 8960 kg/m^3, Cp = 384 J/kg/K, k = 401 W/m/K
    # X7 = 8960*384*401/(567*2730*0.086) = 1.0365e4
    expected = expected_h("cryogenic", 1, 5e4, kw=401.0, rhow=8960.0, Cpw=384.0)
    assert h == pytest.approx(expected, rel=1e-3)


def test_cryogenic_explicit_wall_properties():
    wall = dict(kw=16.0, rhow=8000.0, Cpw=500.0)
    h = Stephan_Abdelsalam(q=5e4, angle=1, correlation="cryogenic",
                           **wall, **FLUID)
    # X7 = 8000*500*16/(567*2730*0.086) = 480.8
    assert h == pytest.approx(expected_h("cryogenic", 1, 5e4, **wall), rel=1e-3)


# LOOKS WRONG: the general equation uses X3^0.371 (Cp*Tsat), expected X4^0.371 (Hvap), because only X4 reproduces the documented example of 26722 while X3 gives about 46270.
# LOOKS WRONG: rhow defaults to 8.96, expected 8960 kg/m^3, because 8.96 is copper's density in g/cm^3 while the parameter is documented in kg/m^3.
# LOOKS WRONG: Tsat is documented in [Pa], expected [K], because it is a saturation temperature and someone could pass a pressure.
# NOT SETTLED: the default contact angles are not listed, notably for 'general'; which angle in degrees should each correlation use when angle is omitted?
# WORDING: the bubble diameter is written as D_d, d_B and D_b, and alpha is never defined; use one symbol and state alpha = k_L/(rho_L*C_p,L).
