import numpy as np
import pytest

from ht.boiling_nucleic import Stephan_Abdelsalam

G = 9.80665  # m/s^2; rtol below also absorbs g = 9.81
RTOL = 1e-3

ORGANIC = dict(rhol=567.0, rhog=18.09, mul=156e-6, kl=0.086, Cpl=2730.0,
               Hvap=272e3, sigma=0.0082, Tsat=437.5)
WATER = dict(rhol=957.854, rhog=0.595593, mul=2.79e-4, kl=0.68, Cpl=4217.0,
             Hvap=2.257e6, sigma=0.0589, Tsat=373.15)
NITROGEN = dict(rhol=806.1, rhog=4.61, mul=1.6e-4, kl=0.1446, Cpl=2041.0,
                Hvap=199e3, sigma=0.00885, Tsat=77.35)
WALL = dict(kw=401.0, rhow=8960.0, Cpw=384.0)

CASES = [
    ("water", WATER, 45.0, 0.673),
    ("hydrocarbon", ORGANIC, 35.0, 0.67),
    ("cryogenic", NITROGEN, 1.0, 0.624),
    ("refrigerant", ORGANIC, 35.0, 0.745),
]


def expected_h(correlation, p, angle, q):
    # Db = 0.0146*theta*sqrt(2*sigma/(g*(rhol - rhog))), theta in degrees
    Db = 0.0146*angle*np.sqrt(2*p["sigma"]/(G*(p["rhol"] - p["rhog"])))
    alpha = p["kl"]/(p["rhol"]*p["Cpl"])
    X1 = q*Db/(p["kl"]*p["Tsat"])
    X3 = p["Cpl"]*p["Tsat"]*Db**2/alpha**2
    X4 = p["Hvap"]*Db**2/alpha**2
    X5 = p["rhog"]/p["rhol"]
    X6 = p["Cpl"]*p["mul"]/p["kl"]
    X7 = (WALL["rhow"]*WALL["Cpw"]*WALL["kw"])/(p["rhol"]*p["Cpl"]*p["kl"])
    X8 = (p["rhol"] - p["rhog"])/p["rhol"]
    if correlation == "water":
        Nu = 0.246e7*X1**0.673*X4**-1.58*X3**1.26*X8**5.22
    elif correlation == "hydrocarbon":
        Nu = 0.0546*X5**0.335*X1**0.67*X8**-4.33*X4**0.248
    elif correlation == "cryogenic":
        Nu = 4.82*X1**0.624*X7**0.117*X3**0.374*X4**-0.329*X5**0.257
    else:
        Nu = 207*X1**0.745*X5**0.581*X6**0.533
    return Nu*p["kl"]/Db


@pytest.mark.parametrize("correlation,props,angle,n", CASES)
@pytest.mark.parametrize("q", [1e3, 2e4, 1e5])
def test_heat_flux_form_matches_equation(correlation, props, angle, n, q):
    result = Stephan_Abdelsalam(q=q, angle=angle, correlation=correlation,
                                **props, **WALL)
    # h = Nu*kl/Db, with the documented correlation for Nu (see expected_h)
    expected = expected_h(correlation, props, angle, q)
    np.testing.assert_allclose(result, expected, rtol=RTOL)


@pytest.mark.parametrize("correlation,props,angle,n", CASES)
def test_excess_temperature_form_matches_equation(correlation, props, angle, n):
    Te = 10.0
    result = Stephan_Abdelsalam(Te=Te, angle=angle, correlation=correlation,
                                **props, **WALL)
    # h = A*q**n and q = h*Te, so h = (A*Te**n)**(1/(1-n)), A = h at q = 1
    A = expected_h(correlation, props, angle, 1.0)
    expected = (A*Te**n)**(1/(1 - n))
    np.testing.assert_allclose(result, expected, rtol=RTOL/(1 - n))


@pytest.mark.parametrize("correlation,props,angle,n",
                         CASES + [("general", ORGANIC, 35.0, 0.674)])
def test_te_and_q_forms_are_consistent(correlation, props, angle, n):
    kwargs = dict(angle=angle, correlation=correlation, **props, **WALL)
    h = Stephan_Abdelsalam(Te=8.0, **kwargs)
    # q = h*Te = h*8
    np.testing.assert_allclose(Stephan_Abdelsalam(q=h*8.0, **kwargs), h,
                               rtol=1e-8)


def test_general_heat_flux_exponent():
    h1 = Stephan_Abdelsalam(q=1e4, angle=35.0, **ORGANIC)
    h2 = Stephan_Abdelsalam(q=2e4, angle=35.0, **ORGANIC)
    # h ~ X1**0.674, so h(2q)/h(q) = 2**0.674
    np.testing.assert_allclose(h2/h1, 2**0.674, rtol=1e-9)


def test_general_excess_temperature_exponent():
    h1 = Stephan_Abdelsalam(Te=5.0, angle=35.0, **ORGANIC)
    h2 = Stephan_Abdelsalam(Te=10.0, angle=35.0, **ORGANIC)
    # h ~ Te**(0.674/(1 - 0.674))
    np.testing.assert_allclose(h2/h1, 2**(0.674/0.326), rtol=1e-9)


def test_general_contact_angle_exponent():
    h1 = Stephan_Abdelsalam(q=1e4, angle=30.0, **ORGANIC)
    h2 = Stephan_Abdelsalam(q=1e4, angle=60.0, **ORGANIC)
    # Db exponent: 0.674 (X1) - 0.35 (X2) + 2*0.371 - 1 (kl/Db) = 0.066
    np.testing.assert_allclose(h2/h1, 2**0.066, rtol=1e-9)


def test_general_is_default_correlation():
    default = Stephan_Abdelsalam(q=1e4, angle=35.0, **ORGANIC)
    named = Stephan_Abdelsalam(q=1e4, angle=35.0, correlation="general",
                               **ORGANIC)
    # same inputs and same correlation, so the ratio is 1
    np.testing.assert_allclose(default, named, rtol=1e-12)


@pytest.mark.parametrize("correlation,props,angle",
                         [("water", WATER, 45.0),
                          ("hydrocarbon", ORGANIC, 35.0),
                          ("refrigerant", ORGANIC, 35.0)])
def test_wall_properties_only_affect_cryogenic(correlation, props, angle):
    kwargs = dict(q=1e4, angle=angle, correlation=correlation, **props)
    base = Stephan_Abdelsalam(**kwargs)
    changed = Stephan_Abdelsalam(kw=15.0, rhow=8000.0, Cpw=500.0, **kwargs)
    # wall properties are documented as cryogenic only, so the ratio is 1
    np.testing.assert_allclose(changed, base, rtol=1e-12)


def test_unknown_correlation_raises_index_error():
    # documented: IndexError for a correlation not in the angle dictionary
    with pytest.raises(IndexError):
        Stephan_Abdelsalam(q=1e4, correlation="not_a_correlation", **ORGANIC)


# NOT SETTLED: The general equation uses X3^0.371, which gives about 1.44e5 for the docstring example, while the example's 26722 matches X4^0.371 (Hvap instead of Cpl*Tsat); I would expect X4, so should the equation be corrected and the code checked against it?
# NOT SETTLED: The default rhow = 8.96 is copper's density in g/cm^3, although the unit given is kg/m^3; I would expect 8960, which changes the cryogenic h by a factor of about 2.24, so which is intended?
# NOT SETTLED: The default contact angles used when angle is omitted are not stated for any correlation, so what value in degrees should each of the five use?
# NOT SETTLED: The documentation does not say what happens when both Te and q are given, so which takes precedence, or should this raise an error?
# NOT SETTLED: Tsat is documented in Pa, but X1 and X3 require a temperature; I would expect K (as the tests assume), so can the author confirm and correct the unit?
