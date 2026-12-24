# generated: haiku / code-visible / ergun-holdup
import numpy as np
import pytest

from fluids.packed_bed import Ergun


def _textbook_ergun(dp, voidage, vs, rho, mu, L):
    """Ergun (1952) pressure drop, written directly in dimensional form:
    dP/L = 150*mu*(1-e)^2*vs/(e^3*dp^2) + 1.75*(1-e)*rho*vs^2/(e^3*dp)
    """
    h = 1.0 - voidage
    viscous = 150.0 * mu * h * h * vs * L / (voidage**3 * dp * dp)
    inertial = 1.75 * h * rho * vs * vs * L / (voidage**3 * dp)
    return viscous + inertial


# Parameter sets (dp [m], voidage [-], vs [m/s], rho [kg/m^3], mu [Pa*s], L [m])
PARAM_SETS = [
    (8e-4, 0.4, 1e-3, 1e3, 1e-3, 1.0),        # docstring case, Re = 0.8
    (2e-3, 0.35, 0.05, 1.2, 1.8e-5, 0.5),     # air through a packed bed
    (5e-3, 0.45, 0.5, 1000.0, 1e-3, 2.0),     # water, higher Re
    (1e-3, 0.30, 0.2, 800.0, 5e-4, 0.1),      # low voidage
    (4e-4, 0.55, 2e-2, 50.0, 2e-5, 3.0),      # high voidage
]


@pytest.mark.parametrize("dp, voidage, vs, rho, mu, L", PARAM_SETS)
def test_matches_textbook_ergun_equation(dp, voidage, vs, rho, mu, L):
    expected = _textbook_ergun(dp, voidage, vs, rho, mu, L)
    actual = Ergun(dp=dp, voidage=voidage, vs=vs, rho=rho, mu=mu, L=L)
    assert actual == pytest.approx(expected, rel=1e-9)


def test_matches_documented_example_value():
    # Value stated in the function's docstring example.
    actual = Ergun(dp=8e-4, voidage=0.4, vs=1e-3, rho=1e3, mu=1e-3)
    assert actual == pytest.approx(1338.8671875, rel=1e-9)


def test_inertial_term_split_matches_separate_contributions():
    # Compare total against viscous-only plus inertial-only textbook terms
    # at a point where both contribute materially (Re ~ 0.8).
    dp, e, vs, rho, mu, L = 8e-4, 0.4, 1e-3, 1e3, 1e-3, 1.0
    h = 1.0 - e
    viscous = 150.0 * mu * h * h * vs * L / (e**3 * dp * dp)
    inertial = 1.75 * h * rho * vs * vs * L / (e**3 * dp)
    actual = Ergun(dp=dp, voidage=e, vs=vs, rho=rho, mu=mu, L=L)
    assert actual == pytest.approx(viscous + inertial, rel=1e-9)


def test_creeping_flow_limit_is_viscous_dominated():
    # As vs -> 0 the Kozeny-type viscous term dominates.
    dp, e, rho, mu, L = 1e-3, 0.4, 1e3, 1e-3, 1.0
    vs = 1e-9
    h = 1.0 - e
    expected = 150.0 * mu * h * h * vs * L / (e**3 * dp * dp)
    actual = Ergun(dp=dp, voidage=e, vs=vs, rho=rho, mu=mu, L=L)
    assert actual == pytest.approx(expected, rel=1e-3)


def test_high_velocity_limit_scales_quadratically_with_velocity():
    # At high Re the inertial term dominates, so doubling vs should
    # approximately quadruple the pressure drop.
    dp, e, rho, mu, L = 5e-3, 0.45, 1000.0, 1e-3, 1.0
    p1 = Ergun(dp=dp, voidage=e, vs=1.0, rho=rho, mu=mu, L=L)
    p2 = Ergun(dp=dp, voidage=e, vs=2.0, rho=rho, mu=mu, L=L)
    assert p2 / p1 == pytest.approx(4.0, rel=1e-2)


@pytest.mark.parametrize("dp, voidage, vs, rho, mu, L", PARAM_SETS)
def test_pressure_drop_linear_in_bed_length(dp, voidage, vs, rho, mu, L):
    p_single = Ergun(dp=dp, voidage=voidage, vs=vs, rho=rho, mu=mu, L=L)
    p_double = Ergun(dp=dp, voidage=voidage, vs=vs, rho=rho, mu=mu, L=2 * L)
    assert p_double == pytest.approx(2.0 * p_single, rel=1e-9)


def test_default_length_is_one_metre():
    args = dict(dp=8e-4, voidage=0.4, vs=1e-3, rho=1e3, mu=1e-3)
    assert Ergun(**args) == pytest.approx(Ergun(**args, L=1.0), rel=1e-12)


def test_pressure_drop_positive_for_physical_inputs():
    for dp, e, vs, rho, mu, L in PARAM_SETS:
        assert Ergun(dp=dp, voidage=e, vs=vs, rho=rho, mu=mu, L=L) > 0.0


def test_pressure_drop_decreases_with_voidage():
    dp, vs, rho, mu, L = 2e-3, 0.05, 1.2, 1.8e-5, 0.5
    voidages = np.linspace(0.30, 0.60, 7)
    drops = [Ergun(dp=dp, voidage=float(e), vs=vs, rho=rho, mu=mu, L=L) for e in voidages]
    assert np.all(np.diff(drops) < 0.0)


def test_pressure_drop_increases_with_velocity():
    dp, e, rho, mu, L = 2e-3, 0.35, 1.2, 1.8e-5, 0.5
    vs_values = np.linspace(0.01, 1.0, 10)
    drops = [Ergun(dp=dp, voidage=e, vs=float(v), rho=rho, mu=mu, L=L) for v in vs_values]
    assert np.all(np.diff(drops) > 0.0)
