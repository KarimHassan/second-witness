import numpy as np
import pytest

from ht.boiling_nucleic import Stephan_Abdelsalam

G = 9.80665  # standard gravity, m/s^2

# Fluid of the documented example
BASE = dict(rhol=567.0, rhog=18.09, mul=156e-6, kl=0.086, Cpl=2730.0,
            Hvap=272e3, sigma=0.0082, Tsat=437.5)

WALL = dict(kw=401.0, rhow=8960.0, Cpw=384.0)  # copper, SI units

# Contact angles in Stephan & Abdelsalam (1980), degrees
ANGLES = {"general": 35.0, "water": 45.0, "hydrocarbon": 35.0,
          "cryogenic": 1.0, "refrigerant": 35.0}

# Exponent of X1 (and therefore of q) in each correlation
N = {"general": 0.674, "water": 0.673, "hydrocarbon": 0.67,
     "cryogenic": 0.624, "refrigerant": 0.745}


def expected_h(correlation, q, angle=None, p=BASE, wall=WALL):
    theta = ANGLES[correlation] if angle is None else angle
    # dB = 0.0146*theta*sqrt(2*sigma/(g*(rhol - rhog)))
    dB = 0.0146*theta*np.sqrt(2*p["sigma"]/(G*(p["rhol"] - p["rhog"])))
    alpha = p["kl"]/(p["rhol"]*p["Cpl"])  # thermal diffusivity
    X1 = q*dB/(p["kl"]*p["Tsat"])
    X2 = alpha**2*p["rhol"]/(p["sigma"]*dB)
    X3 = p["Cpl"]*p["Tsat"]*dB**2/alpha**2
    X4 = p["Hvap"]*dB**2/alpha**2
    X5 = p["rhog"]/p["rhol"]
    X6 = p["Cpl"]*p["mul"]/p["kl"]
    X7 = wall["rhow"]*wall["Cpw"]*wall["kw"]/(p["rhol"]*p["Cpl"]*p["kl"])
    X8 = (p["rhol"] - p["rhog"])/p["rhol"]
    if correlation == "general":
        # The 0.371 exponent belongs to X4 (latent heat group), as in the
        # paper; this reproduces the documented example, X3 does not.
        Nu = 0.23*X1**0.674*X2**0.35*X4**0.371*X5**0.297*X8**-1.73
    elif correlation == "water":
        Nu = 0.246e7*X1**0.673*X4**-1.58*X3**1.26*X8**5.22
    elif correlation == "hydrocarbon":
        Nu = 0.0546*X5**0.335*X1**0.67*X8**-4.33*X4**0.248
    elif correlation == "cryogenic":
        Nu = 4.82*X1**0.624*X7**0.117*X3**0.374*X4**-0.329*X5**0.257
    else:
        Nu = 207*X1**0.745*X5**0.581*X6**0.533
    return Nu*p["kl"]/dB


def test_documented_example():
    # dB = 8.919e-4 m, X1 = 3.840e-4*h/16.2..., X4 = 7.010e13
    # solving h = Nu(q = h*16.2)*kl/dB gives h = 26722.44
    h = Stephan_Abdelsalam(Te=16.2, angle=35, **BASE)
    assert h == pytest.approx(26722.441071108373, rel=1e-4)


def test_general_from_heat_flux_of_example():
    # q = h*Te = 26722.441*16.2 = 432903.5 W/m^2, so h = 26722.44
    h = Stephan_Abdelsalam(q=432903.545, angle=35, **BASE)
    assert h == pytest.approx(26722.441, rel=1e-4)


@pytest.mark.parametrize("correlation", list(N))
def test_heat_flux_form_with_explicit_angle(correlation):
    q = 5e4
    # h = Nu*kl/dB from the documented correlation, theta = 40 degrees
    expected = expected_h(correlation, q, angle=40.0)
    h = Stephan_Abdelsalam(q=q, angle=40.0, correlation=correlation,
                           **WALL, **BASE)
    assert h == pytest.approx(expected, rel=1e-3)


@pytest.mark.parametrize("correlation", list(N))
def test_default_contact_angle(correlation):
    q = 5e4
    # theta = 45 (water), 1 (cryogenic), 35 (others), then h = Nu*kl/dB
    expected = expected_h(correlation, q)
    h = Stephan_Abdelsalam(q=q, correlation=correlation, **WALL, **BASE)
    assert h == pytest.approx(expected, rel=1e-3)


@pytest.mark.parametrize("correlation", list(N))
def test_excess_temperature_form(correlation):
    Te = 12.0
    n = N[correlation]
    # h = C*q^n with C = h(q=1); q = h*Te, so h = (C*Te^n)^(1/(1-n))
    C = expected_h(correlation, 1.0)
    expected = (C*Te**n)**(1.0/(1.0 - n))
    h = Stephan_Abdelsalam(Te=Te, correlation=correlation, **WALL, **BASE)
    assert h == pytest.approx(expected, rel=5e-3)


@pytest.mark.parametrize("correlation", list(N))
def test_heat_flux_scaling(correlation):
    h1 = Stephan_Abdelsalam(q=1e4, correlation=correlation, **WALL, **BASE)
    h2 = Stephan_Abdelsalam(q=2e4, correlation=correlation, **WALL, **BASE)
    # h is proportional to q^n, so h2/h1 = 2^n
    assert h2/h1 == pytest.approx(2.0**N[correlation], rel=1e-9)


def test_default_correlation_is_general():
    # same inputs, so h = general correlation at q = 5e4
    expected = expected_h("general", 5e4)
    assert Stephan_Abdelsalam(q=5e4, **BASE) == pytest.approx(expected, rel=1e-3)


def test_default_wall_properties_are_copper_in_si_units():
    # X7 uses kw = 401 W/m/K, rhow = 8960 kg/m^3, Cpw = 384 J/kg/K
    expected = expected_h("cryogenic", 5e4)
    h = Stephan_Abdelsalam(q=5e4, correlation="cryogenic", **BASE)
    assert h == pytest.approx(expected, rel=1e-3)


# LOOKS WRONG: the general correlation is written with X3^0.371, I would expect X4^0.371, because the paper uses the latent heat group and only X4 reproduces the example (X3 gives about 1.4e5 instead of 26722).
# LOOKS WRONG: rhow defaults to 8.96 with unit kg/m^3, I would expect 8960, because copper is 8.96 g/cm^3, which is 8960 kg/m^3.
# LOOKS WRONG: Tsat is documented in [Pa], I would expect [K], because it is a saturation temperature and X1 and X3 need kelvin.
