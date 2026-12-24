# generated: haiku / informed / ergun-holdup
import pytest
from fluids.packed_bed import Ergun


REL = 1e-9


def _documented_dp(dp, voidage, vs, rho, mu, L=1.0):
    # Documented equation:
    # dP = 150*mu*(1-e)^2*vs*L/(e^3*dp^2) + 1.75*(1-e)*rho*vs^2*L/(e^3*dp)
    h = 1.0 - voidage
    laminar = 150.0 * mu * h**2 * vs * L / (voidage**3 * dp**2)
    turbulent = 1.75 * h * rho * vs**2 * L / (voidage**3 * dp)
    return laminar + turbulent


def test_returns_float():
    assert isinstance(Ergun(dp=8E-4, voidage=0.4, vs=1E-3, rho=1E3, mu=1E-3), float)


def test_docstring_example_matches_documented_equation():
    # dp=8e-4, e=0.4, vs=1e-3, rho=1000, mu=1e-3, L=1
    # laminar:   150*1e-3*(0.6)^2*1e-3*1 / (0.4^3*(8e-4)^2)
    #          = 150*1e-3*0.36*1e-3 / (0.064*6.4e-7)
    #          = 5.4e-5 / 4.096e-8 = 1318.359375
    # turbulent: 1.75*0.6*1000*(1e-3)^2*1 / (0.064*8e-4)
    #          = 1.05e-3 / 5.12e-5 = 20.5078125
    # total = 1318.359375 + 20.5078125 = 1338.8671875
    expected = 1338.8671875
    assert Ergun(dp=8E-4, voidage=0.4, vs=1E-3, rho=1E3, mu=1E-3) == pytest.approx(expected, rel=REL)


def test_small_re_case_both_terms():
    # dp=1e-3, e=0.5, vs=2e-3, rho=1000, mu=1e-3, L=2
    # Re = 1e-3*1000*2e-3/1e-3 = 2
    # laminar:   150*1e-3*(0.5)^2*2e-3*2 / (0.5^3*(1e-3)^2)
    #          = 1.5e-4 / 1.25e-7 = 1200
    # turbulent: 1.75*0.5*1000*(2e-3)^2*2 / (0.5^3*1e-3)
    #          = 7e-3 / 1.25e-4 = 56
    # total = 1256
    expected = 1256.0
    assert Ergun(dp=1E-3, voidage=0.5, vs=2E-3, rho=1E3, mu=1E-3, L=2.0) == pytest.approx(expected, rel=REL)


def test_turbulent_dominated_case_both_terms():
    # dp=1e-2, e=0.4, vs=0.1, rho=1000, mu=1e-3, L=1
    # Re = 1e-2*1000*0.1/1e-3 = 1000
    # laminar:   150*1e-3*(0.6)^2*0.1*1 / (0.4^3*(1e-2)^2)
    #          = 5.4e-3 / 6.4e-6 = 843.75
    # turbulent: 1.75*0.6*1000*(0.1)^2*1 / (0.4^3*1e-2)
    #          = 10.5 / 6.4e-4 = 16406.25
    # total = 843.75 + 16406.25 = 17250
    expected = 17250.0
    assert Ergun(dp=1E-2, voidage=0.4, vs=0.1, rho=1E3, mu=1E-3, L=1.0) == pytest.approx(expected, rel=REL)


def test_dimensionless_fp_matches_documented_form():
    # Case: dp=1e-3, e=0.5, vs=2e-3, rho=1000, mu=1e-3, L=2, Re=2
    # Documented: fp = (150 + 1.75*Re/(1-e)) * (1-e)^2 / (e^3*Re)
    #           = (150 + 1.75*2/0.5) * 0.25 / (0.125*2)
    #           = (150 + 7) * 0.25 / 0.25 = 157
    # fp = dp*dP/(rho*vs^2*L) = 1e-3*1256 / (1000*4e-6*2) = 1.256/8e-3 = 157
    dp, e, vs, rho, mu, L = 1E-3, 0.5, 2E-3, 1E3, 1E-3, 2.0
    dP = Ergun(dp=dp, voidage=e, vs=vs, rho=rho, mu=mu, L=L)
    fp = dp * dP / (rho * vs**2 * L)
    assert fp == pytest.approx(157.0, rel=REL)


def test_pressure_drop_linear_in_length():
    # Documented equation is linear in L: dP(L=2.5) = 2.5 * dP(L=1)
    # Case dp=1e-2, e=0.4, vs=0.1, rho=1000, mu=1e-3: dP(L=1) = 17250
    # so dP(L=2.5) = 2.5*17250 = 43125
    base = Ergun(dp=1E-2, voidage=0.4, vs=0.1, rho=1E3, mu=1E-3, L=1.0)
    assert base == pytest.approx(17250.0, rel=REL)
    assert Ergun(dp=1E-2, voidage=0.4, vs=0.1, rho=1E3, mu=1E-3, L=2.5) == pytest.approx(43125.0, rel=REL)


def test_default_length_is_one():
    explicit = Ergun(dp=1E-2, voidage=0.4, vs=0.1, rho=1E3, mu=1E-3, L=1.0)
    default = Ergun(dp=1E-2, voidage=0.4, vs=0.1, rho=1E3, mu=1E-3)
    assert default == pytest.approx(explicit, rel=REL)


def test_pressure_drop_increases_with_velocity():
    # Both documented terms increase with vs, so dP must increase strictly.
    velocities = [1E-3, 1E-2, 1E-1, 1.0]
    results = [Ergun(dp=1E-3, voidage=0.4, vs=v, rho=1E3, mu=1E-3) for v in velocities]
    assert all(a < b for a, b in zip(results, results[1:]))


@pytest.mark.parametrize(
    "dp, voidage, vs, rho, mu, L",
    [
        (1E-3, 0.5, 2E-3, 1E3, 1E-3, 2.0),
        (1E-2, 0.4, 0.1, 1E3, 1E-3, 1.0),
        (8E-4, 0.4, 1E-3, 1E3, 1E-3, 1.0),
        (2E-3, 0.35, 5E-3, 1.2, 1.8E-5, 0.8),
        (5E-4, 0.45, 1E-2, 800.0, 2E-3, 0.3),
        (3E-3, 0.6, 0.02, 1.0, 1.8E-5, 1.5),
    ],
)
def test_matches_documented_equation_over_grid(dp, voidage, vs, rho, mu, L):
    expected = _documented_dp(dp, voidage, vs, rho, mu, L)
    assert Ergun(dp=dp, voidage=voidage, vs=vs, rho=rho, mu=mu, L=L) == pytest.approx(expected, rel=REL)
