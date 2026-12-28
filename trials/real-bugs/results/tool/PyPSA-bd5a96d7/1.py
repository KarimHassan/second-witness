import numpy as np
import pytest
import xarray as xr

import pypsa
from pypsa.optimization.constraints import define_secant_loss_constraints


def _line_network(extendable=False, s_nom_max=np.inf):
    n = pypsa.Network()
    n.set_snapshots([0, 1])
    n.add("Bus", ["a", "b"], v_nom=100)
    # r_pu = r / v_nom^2 = 100 / 100^2 = 0.01
    n.add(
        "Line",
        "l",
        bus0="a",
        bus1="b",
        r=100,
        x=100,
        s_nom=200,
        s_nom_extendable=extendable,
        s_nom_max=s_nom_max,
    )
    n.add("Generator", "g", bus="a", p_nom=500, marginal_cost=1)
    n.add("Load", "d", bus="b", p_set=50)
    return n


def _transformer_network():
    n = pypsa.Network()
    n.set_snapshots([0, 1])
    n.add("Bus", "a", v_nom=380)
    n.add("Bus", "b", v_nom=110)
    # r_pu = r / s_nom = 0.01 / 100 = 1e-4
    n.add("Transformer", "t", bus0="a", bus1="b", r=0.01, x=0.1, s_nom=100)
    n.add("Generator", "g", bus="a", p_nom=500, marginal_cost=1)
    n.add("Load", "d", bus="b", p_set=50)
    return n


def _apply(n, component="Line", **kwargs):
    n.calculate_dependent_values()
    n.optimize.create_model()
    flow = n.model[f"{component}-s"]
    n.model.add_variables(lower=0, coords=flow.coords, name=f"{component}-loss")
    before = set(n.model.constraints)
    define_secant_loss_constraints(n, n.snapshots, component, **kwargs)
    return [name for name in n.model.constraints if name not in before]


def _label(n, variable, snapshot, branch):
    labels = n.model[variable].labels
    dim = next(d for d in labels.dims if d != "snapshot")
    return labels.sel({"snapshot": snapshot, dim: branch}).item()


def _rows(n, new, component, branch, snapshot):
    """Return (a_loss, a_flow, sign, rhs, has_other) for rows on this loss variable."""
    loss = _label(n, f"{component}-loss", snapshot, branch)
    flow = _label(n, f"{component}-s", snapshot, branch)
    rows = []
    for name in new:
        con = n.model.constraints[name]
        labels = con.labels
        coeffs, variables = xr.broadcast(con.coeffs, con.vars)
        term = next(d for d in variables.dims if d not in labels.dims)
        order = (*labels.dims, term)
        size = variables.sizes[term]
        C = coeffs.transpose(*order).values.reshape(-1, size)
        V = variables.transpose(*order).values.reshape(-1, size)
        sign = con.sign.broadcast_like(labels).transpose(*labels.dims).values.ravel()
        rhs = con.rhs.broadcast_like(labels).transpose(*labels.dims).values.ravel()
        for i, label in enumerate(labels.values.ravel()):
            if label == -1:
                continue
            a_loss = C[i][V[i] == loss].sum()
            if a_loss == 0:
                continue
            a_flow = C[i][V[i] == flow].sum()
            other = (V[i] != loss) & (V[i] != flow) & (V[i] != -1) & (C[i] != 0)
            rows.append((a_loss, a_flow, str(sign[i]), rhs[i], bool(other.any())))
    return rows


def _interval(rows, p):
    """Smallest and largest loss permitted by the rows at flow p."""
    low, high = 0.0, np.inf
    for a_loss, a_flow, sign, rhs, other in rows:
        assert not other
        value = (rhs - a_flow * p) / a_loss
        if sign.startswith("="):
            low, high = max(low, value), min(high, value)
        elif (sign.startswith(">")) == (a_loss > 0):
            low = max(low, value)
        else:
            high = min(high, value)
    return low, high


def test_loss_bound_overestimates_quadratic_curve():
    n = _line_network()
    new = _apply(n)
    rows = _rows(n, new, "Line", "l", 0)
    for p in np.linspace(-200, 200, 801):
        low, high = _interval(rows, p)
        true = 0.01 * p**2  # L(p) = r * p^2
        assert low >= true - 1e-6
        assert high >= low - 1e-6


@pytest.mark.parametrize("atol, rtol", [(1, 0.1), (4, 0.01), (2, 0.3)])
def test_approximation_error_within_tolerances(atol, rtol):
    n = _line_network()
    new = _apply(n, atol=atol, rtol=rtol)
    rows = _rows(n, new, "Line", "l", 0)
    for p in np.linspace(-200, 200, 801):
        true = 0.01 * p**2  # L(p) = r * p^2
        # atol governs small flows, rtol large ones: allowed = max(atol, rtol*L)
        allowed = max(atol, rtol * true)
        low, _ = _interval(rows, p)
        assert low - true <= allowed + 1e-6


@pytest.mark.parametrize(
    "p, lower, upper",
    [
        (0, 0, 1),  # L = 0; allowed error max(1, 0) = 1
        (10, 1, 2),  # L = 0.01*100 = 1; allowed max(1, 0.1) = 1
        (100, 100, 110),  # L = 0.01*10^4 = 100; allowed max(1, 10) = 10
        (200, 400, 440),  # L = 0.01*4*10^4 = 400; allowed max(1, 40) = 40
        (-200, 400, 440),  # same as +200 since L is even in p
    ],
)
def test_loss_values_at_selected_flows(p, lower, upper):
    n = _line_network()
    new = _apply(n)
    for snapshot in n.snapshots:
        low, high = _interval(_rows(n, new, "Line", "l", snapshot), p)
        assert lower - 1e-6 <= low <= upper + 1e-6
        assert high >= low - 1e-6


def test_loss_bound_symmetric_in_flow_direction():
    n = _line_network()
    new = _apply(n)
    rows = _rows(n, new, "Line", "l", 0)
    for p in np.linspace(0, 200, 101):
        assert _interval(rows, p)[0] == pytest.approx(_interval(rows, -p)[0], abs=1e-6)


@pytest.mark.parametrize("max_segments", [1, 3, 20])
def test_number_of_constraints_capped(max_segments):
    n = _line_network()
    new = _apply(n, atol=1e-4, rtol=1e-4, max_segments=max_segments)
    for snapshot in n.snapshots:
        rows = _rows(n, new, "Line", "l", snapshot)
        secants = [row for row in rows if row[1] != 0]
        assert 0 < len(secants) <= 2 * max_segments  # both directions


def test_secants_independent_of_s_nom_max():
    results = []
    for s_nom_max in [300, 3000]:
        n = _line_network(extendable=True, s_nom_max=s_nom_max)
        new = _apply(n)
        rows = _rows(n, new, "Line", "l", 0)
        results.append(
            sorted(
                (a_flow / a_loss, rhs / a_loss)
                for a_loss, a_flow, _, rhs, _ in rows
                if a_flow != 0
            )
        )
    assert len(results[0]) > 0
    assert len(results[0]) == len(results[1])
    np.testing.assert_allclose(results[0], results[1])


def test_transformer_losses_within_tolerances():
    n = _transformer_network()
    new = _apply(n, "Transformer", atol=0.01, rtol=0.1)
    rows = _rows(n, new, "Transformer", "t", 0)
    for p in np.linspace(-100, 100, 401):
        true = 1e-4 * p**2  # L(p) = r_pu * p^2
        allowed = max(0.01, 0.1 * true)  # max(atol, rtol*L)
        low, _ = _interval(rows, p)
        assert true - 1e-8 <= low <= true + allowed + 1e-8


# LOOKS WRONG: secants are stated to overestimate losses while max_segments caps their number, I would expect a stated condition, because a capped set cannot both meet atol/rtol and cover arbitrarily large flows, and secants extrapolated past their last breakpoint underestimate.

# NOT SETTLED: when max_segments is too small to meet atol and rtol over the whole flow range, should the author give up accuracy (wider segments) or range coverage (and with it overestimation)?
