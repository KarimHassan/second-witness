import numpy as np
import pytest

from ht.boiling_nucleic import Stephan_Abdelsalam

G = 9.80665  # standard gravity, m/s^2

# Case taken from the documented example
HC = dict(rhol=567.0, rhog=18.09, mul=156e-6, kl=0.086, Cpl=2730.0,
          Hvap=272e3, sigma=0.0082, Tsat=437.5)
# Saturated water near 1 atm
WATER = dict(rhol=957.9, rhog=0.5956, mul=2.82e-4, kl=0.68, Cpl=4217.0,
             Hvap=2.257e6, sigma=0.0589, Tsat=373.15)
# Saturated nitrogen near 1 atm
N2 = dict(rhol=806.0, rhog=4.6, mul=1.6e-4, kl=0.14, Cpl=2040.0,
          Hvap=1.99e5, sigma=0.0089, Tsat=77.36)
# Copper wall in SI units, always passed explicitly
WALL = dict(kw=401.0, rhow=8960.0, Cpw=384.0)


def expected_h(p, q, angle, correlation, wall=WALL):
    rhol, rhog, kl, Cpl = p["rhol"], p["rhog"], p["kl"], p["Cpl"]
    # D = 0.0146*theta*sqrt(2*sigma/(g*(rhol - rhog))), theta in degrees
    D = 0.0146*angle*np.sqrt(2*p["sigma"]/(G*(rhol - rhog)))
    a = kl/(rhol*Cpl)  # thermal diffusivity
    X1 = q*D/(kl*p["Tsat"])
    X2 = a**2*rhol/(p["sigma"]*D)
    X3 = Cpl*p["Tsat"]*D**2/a**2
    X4 = p["Hvap"]*D**2/a**2
    X5 = rhog/rhol
    X6 = Cpl*p["mul"]/kl
    X7 = wall["rhow"]*wall["Cpw"]*wall["kw"]/(rhol*Cpl*kl)
    X8 = (rhol - rhog)/rhol
    if correlation == "general":
        return 0.23*X1**0.674*X2**0.35*X3**0.371*X5**0.297*X8**-1.73*kl/D
    if correlation == "water":
        return 0.246e7*X1**0.673*X4**-1.58*X3**1.26*X8**5.22*kl/D
    if correlation == "hydrocarbon":
        return 0.0546*X5**0.335*X1**0.67*X8**-4.33*X4**0.248*kl/D
    if correlation == "cryogenic":
        return (4.82*X1**0.624*X7**0.117*X3**0.374*X4**-0.329
                * X5**0.257*kl/D)
    if correlation == "refrigerant":
        return 207*X1**0.745*X5**0.581*X6**0.533*kl/D
    raise ValueError(correlation)


CASES = [
    ("general", HC, 35.0, 0.674),
    ("water", WATER, 45.0, 0.673),
    ("hydrocarbon", HC, 35.0, 0.67),
    ("cryogenic", N2, 1.0, 0.624),
    ("refrigerant", HC, 35.0, 0.745),
]


@pytest.mark.parametrize("correlation,props,angle,n", CASES)
@pytest.mark.parametrize("q", [1e3, 2e4, 1.5e5])
def test_heat_flux_form(correlation, props, angle, n, q):
    # arithmetic: documented correlation, written out in expected_h
    expected = expected_h(props, q, angle, correlation)
    result = Stephan_Abdelsalam(q=q, angle=angle, correlation=correlation,
                                **props, **WALL)
    assert result == pytest.approx(expected, rel=1e-6)


@pytest.mark.parametrize("correlation,props,angle,n", CASES)
@pytest.mark.parametrize("Te", [5.0, 16.2])
def test_excess_temperature_form(correlation, props, angle, n, Te):
    # h = A*q^n and q = h*Te, so h = (A*Te^n)^(1/(1-n)); A = h at q = 1
    A = expected_h(props, 1.0, angle, correlation)
    expected = (A*Te**n)**(1.0/(1.0 - n))
    result = Stephan_Abdelsalam(Te=Te, angle=angle, correlation=correlation,
                                **props, **WALL)
    assert result == pytest.approx(expected, rel=1e-6)


@pytest.mark.parametrize("correlation,props,angle", [
    ("water", WATER, 45.0),
    ("hydrocarbon", HC, 35.0),
    ("cryogenic", N2, 1.0),
    ("refrigerant", HC, 35.0),
])
def test_automatic_contact_angle(correlation, props, angle):
    # contact angles from the paper: water 45, cryogenic 1, others 35 degrees
    expected = expected_h(props, 2e4, angle, correlation)
    result = Stephan_Abdelsalam(q=2e4, correlation=correlation,
                                **props, **WALL)
    assert result == pytest.approx(expected, rel=1e-6)


def test_documented_example():
    expected = 26722.441071108373  # value printed in the documentation
    result = Stephan_Abdelsalam(Te=16.2, angle=35, **HC)
    assert result == pytest.approx(expected, rel=1e-6)


def test_default_correlation_is_general():
    expected = expected_h(HC, 2e4, 35.0, "general")  # general equation
    result = Stephan_Abdelsalam(q=2e4, angle=35.0, **HC)
    assert result == pytest.approx(expected, rel=1e-6)


def test_explicit_angle_overrides_automatic_angle():
    expected = expected_h(WATER, 2e4, 60.0, "water")  # theta = 60, not 45
    result = Stephan_Abdelsalam(q=2e4, angle=60.0, correlation="water",
                                **WATER)
    assert result == pytest.approx(expected, rel=1e-6)


def test_cryogenic_wall_properties_are_used():
    steel = dict(kw=16.0, rhow=8000.0, Cpw=500.0)
    # only X7 changes, so h ratio = (8000*500*16/(8960*384*401))^0.117
    expected_ratio = (8000.0*500.0*16.0/(8960.0*384.0*401.0))**0.117
    h_steel = Stephan_Abdelsalam(q=2e4, correlation="cryogenic", angle=1.0,
                                 **N2, **steel)
    h_copper = Stephan_Abdelsalam(q=2e4, correlation="cryogenic", angle=1.0,
                                  **N2, **WALL)
    assert h_steel/h_copper == pytest.approx(expected_ratio, rel=1e-9)

# LOOKS WRONG: the default `rhow` is 8.96 with unit kg/m^3 and described as copper, but I would expect 8960 kg/m^3, since 8.96 is the value in g/cm^3 and would distort X7 in the cryogenic correlation.
# LOOKS WRONG: `Tsat` is given in [Pa], but I would expect [K], since it is a saturation temperature and X1 and X3 require one.
# LOOKS WRONG: an IndexError is documented for a correlation missing from a dictionary, but I would expect a KeyError, which is what a failed dictionary lookup raises.
# LOOKS WRONG: the bubble diameter is written as D_d, d_B and D_b, and vapor density as rho_V and rho_g, but I would expect one symbol for each, since the equations do not say these are the same.

# NOT SETTLED: the automatic contact angle for the 'general' correlation is not stated; which angle should it use when `angle` is omitted?

# WORDING: "a evaporator" and "A IndexError", and the correction is "an evaporator" and "An IndexError".
