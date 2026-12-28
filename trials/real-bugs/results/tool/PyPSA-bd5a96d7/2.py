import numpy as np
import pytest
import xarray as xr

from pypsa.networks import Network
from pypsa.optimization.constraints import define_secant_loss_constraints

# Line: r_pu = r / v_nom^2 = 72.2 / 380^2 = 72.2 / 144400 = 5e-4
# Transformer: r_pu = r / s_nom = 0.5 / 1000 = 5e-4
R_PU = 5e-4

# Flows within +/- s_nom = 1000, in both directions
FLOWS = [-1000.0, -730.0, -410.0, -95.0, -20.0, 15.0, 60.0, 333.0, 685.0, 1000.0]


def build(component, flows, **branch_kwargs):
    """Radial two-bus network in which the branch flow equals the load."""
    n = Network()
    n.set_snapshots(range(len(flows)))
    n.add("Bus", ["a", "b"], v_nom=380)
    n.add("Generator", "gen", bus="a", p_nom=5000, p_min_pu=-1, marginal_cost=1)
    n.add("Load", "load", bus="b", p_set=list(flows))
    kwargs = {"bus0": "a", "bus1": "b", "s_nom": 1000, "x": 72.2}
    if component == "Line":
        kwargs["r"] = 72.2
    else:
        kwargs["x"] = 0.1
        kwargs["r"] = 0.5
    kwargs.update(branch_kwargs)
    n.add(component, "branch", **kwargs)
    n.calculate_dependent_values()
    n.optimize.create_model()
    flow = n.model.variables[f"{component}-s"]
    n.model.add_variables(
        lower=xr.zeros_like(flow.lower, dtype=float), name=f"{component}-loss"
    )
    return n


def solve_losses(n, component):
    """Smallest loss the constraints allow in each snapshot."""
    m = n.model
    m.add_objective(m.variables[f"{component}-loss"].sum(), overwrite=True)
    status, _ = m.solve(solver_name="highs")
    assert status == "ok"
    return m.solution[f"{component}-loss"].values.ravel()


def losses_for(component="Line", flows=FLOWS, branch_kwargs=None, **options):
    n = build(component, flows, **(branch_kwargs or {}))
    define_secant_loss_constraints(n, n.snapshots, component, **options)
    return solve_losses(n, component)


@pytest.mark.parametrize("component", ["Line", "Transformer"])
def test_secants_never_underestimate_quadratic_loss(component):
    loss = losses_for(component)
    # L(p) = r * p^2 = 5e-4 * p^2, e.g. p=1000 gives 500, p=60 gives 1.8
    exact = R_PU * np.array(FLOWS) ** 2
    assert np.all(loss >= exact - 1e-5)


@pytest.mark.parametrize("component", ["Line", "Transformer"])
def test_default_tolerances_are_met(component):
    loss = losses_for(component)
    exact = R_PU * np.array(FLOWS) ** 2
    # allowed error = max(atol, rtol * L) = max(1, 0.1 * 5e-4 * p^2)
    # e.g. p=1000 gives max(1, 50) = 50; p=60 gives max(1, 0.18) = 1
    allowed = np.maximum(1.0, 0.1 * exact)
    assert np.all(loss - exact <= allowed + 1e-5)


def test_tight_absolute_tolerance_is_met():
    loss = losses_for(atol=0.5, rtol=1e-6)
    exact = R_PU * np.array(FLOWS) ** 2
    # secant error over width d is at most r*d^2/4; error 0.5 gives
    # d = 2*sqrt(0.5 / 5e-4) = 63.2, so 1000 / 63.2 -> 16 segments <= 20
    # allowed error = max(0.5, 1e-6 * 500 = 0.0005) = 0.5
    allowed = np.maximum(0.5, 1e-6 * exact)
    assert np.all(loss - exact <= allowed + 1e-5)


def test_loss_is_independent_of_flow_direction():
    flows = [-850.0, 850.0, -275.0, 275.0, -40.0, 40.0]
    loss = losses_for(flows=flows)
    # L(p) = r * p^2 is even in p, so each pair must agree
    np.testing.assert_allclose(loss[0::2], loss[1::2], atol=1e-5)


@pytest.mark.parametrize("max_segments", [1, 3, 7])
def test_number_of_constraints_respects_segment_cap(max_segments):
    n = build("Line", [500.0])
    before = set(n.model.constraints)
    define_secant_loss_constraints(
        n, n.snapshots, "Line", atol=1e-4, rtol=1e-4, max_segments=max_segments
    )
    added = set(n.model.constraints) - before
    count = sum(int((n.model.constraints[k].labels.values != -1).sum()) for k in added)
    # one branch, one snapshot: at most 2 * max_segments constraints
    assert 0 < count <= 2 * max_segments


def test_capped_segments_still_overestimate():
    loss = losses_for(atol=1e-4, rtol=1e-4, max_segments=3)
    # L(p) = 5e-4 * p^2
    exact = R_PU * np.array(FLOWS) ** 2
    assert np.all(loss >= exact - 1e-5)


def test_losses_do_not_depend_on_s_nom_max():
    flows = [-600.0, -130.0, 250.0, 900.0]
    results = [
        losses_for(
            flows=flows,
            branch_kwargs={"s_nom_extendable": True, "s_nom_max": s_nom_max},
        )
        for s_nom_max in (2000.0, 8000.0)
    ]
    np.testing.assert_allclose(results[0], results[1], atol=1e-5)


# NOT SETTLED: the docs say the secants are independent of s_nom_max but not what flow range they cover, so which maximum flow sets the breakpoints for extendable branches?
