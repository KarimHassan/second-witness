import numpy as np
import pandas as pd
import pytest
import xarray as xr

import pypsa
from pypsa.optimization.constraints import define_kirchhoff_voltage_constraints

# Lines use v_nom = 380 kV, so v_nom**2 = 144400 and x_pu = x / 144400.
X1 = 14.44  # x_pu = 1e-4, coefficient 1e5 * 1e-4 = 10
X2 = 28.88  # x_pu = 2e-4, coefficient 1e5 * 2e-4 = 20
X3 = 43.32  # x_pu = 3e-4, coefficient 1e5 * 3e-4 = 30


def _network(buses=3, snapshots=2, carrier="AC"):
    n = pypsa.Network()
    n.set_snapshots(range(snapshots))
    for i in range(buses):
        n.add("Bus", f"b{i}", v_nom=380.0, carrier=carrier)
    n.add("Generator", "gen", bus="b0", p_nom=100.0, marginal_cost=1.0)
    n.add("Load", "load", bus="b1", p_set=10.0)
    return n


def _line(n, name, bus0, bus1, **kwargs):
    n.add("Line", name, bus0=bus0, bus1=bus1, s_nom=1000.0, **kwargs)


def _triangle(snapshots=2):
    n = _network(snapshots=snapshots)
    _line(n, "l0", "b0", "b1", x=X1)
    _line(n, "l1", "b1", "b2", x=X2)
    _line(n, "l2", "b2", "b0", x=X3)
    return n


def _rows(n, sns=None, multi=False, **kwargs):
    """Build the model, redefine KVL with the function, and decode its rows."""
    if multi:
        m = n.optimize.create_model(multi_investment_periods=True)
    else:
        m = n.optimize.create_model()
    if "Kirchhoff-Voltage-Law" in list(m.constraints):
        m.remove_constraints("Kirchhoff-Voltage-Law")
    before = set(m.constraints)
    define_kirchhoff_voltage_constraints(
        n, n.snapshots if sns is None else sns, **kwargs
    )
    added = [c for c in m.constraints if c not in before]

    lookup = {}
    for var_name in m.variables:
        labels = m.variables[var_name].labels
        for idx in np.ndindex(labels.shape):
            coords = {d: labels.indexes[d][i] for d, i in zip(labels.dims, idx)}
            snapshot = coords.pop("snapshot", None)
            component = next(iter(coords.values()), None)
            lookup[int(labels.values[idx])] = (var_name, component, snapshot)

    rows = []
    for con_name in added:
        con = m.constraints[con_name]
        dims = [d for d in con.vars.dims if d != "_term"]
        variables = con.vars.transpose(*dims, "_term")
        coeffs = con.coeffs.broadcast_like(con.vars).transpose(*dims, "_term")
        template = variables.isel(_term=0, drop=True)
        rhs, labels, sign = (
            xr.broadcast(a, template)[0].transpose(*dims).values
            for a in (con.rhs, con.labels, con.sign)
        )
        for idx in np.ndindex(template.shape):
            if labels[idx] == -1:
                continue
            terms = {}
            for var, coeff in zip(variables.values[idx], coeffs.values[idx]):
                if var == -1 or not np.isfinite(coeff):
                    continue
                key = lookup[int(var)]
                terms[key] = terms.get(key, 0.0) + float(coeff)
            terms = {k: v for k, v in terms.items() if v != 0}
            if terms:
                rows.append(
                    {"terms": terms, "rhs": float(rhs[idx]), "sign": str(sign[idx])}
                )
    return rows


def _by_component(row):
    return {key[1]: value for key, value in row["terms"].items()}


def _oriented(row, reference):
    """Coefficients with the arbitrary cycle direction fixed by one branch."""
    coeffs = _by_component(row)
    direction = np.sign(coeffs[reference])
    return {k: v * direction for k, v in coeffs.items()}


def test_triangle_has_one_equality_per_snapshot_with_scaled_reactances():
    rows = _rows(_triangle())
    # one independent cycle (3 branches - 3 buses + 1) * 2 snapshots = 2 rows
    assert len(rows) == 2
    for row in rows:
        assert row["sign"] == "="
        # no phase shift, so the constant is 0
        assert row["rhs"] == pytest.approx(0.0)
        # all lines point the same way round: 10, 20, 30
        assert _oriented(row, "l0") == pytest.approx(
            {"l0": 10.0, "l1": 20.0, "l2": 30.0}
        )
    # each row couples the flows of a single snapshot, and both are covered
    snapshots = [{key[2] for key in row["terms"]} for row in rows]
    assert all(len(s) == 1 for s in snapshots)
    assert set().union(*snapshots) == {0, 1}


def test_reversed_line_gets_opposite_sign():
    n = _network(snapshots=1)
    _line(n, "l0", "b0", "b1", x=X1)
    _line(n, "l1", "b1", "b2", x=X2)
    _line(n, "l2", "b0", "b2", x=X3)
    rows = _rows(n)
    assert len(rows) == 1
    # l2 runs against the cycle direction of l0 and l1: -30
    assert _oriented(rows[0], "l0") == pytest.approx(
        {"l0": 10.0, "l1": 20.0, "l2": -30.0}
    )


def test_parallel_lines_form_a_cycle():
    n = _network(buses=2, snapshots=1)
    _line(n, "l0", "b0", "b1", x=X1)
    _line(n, "l1", "b0", "b1", x=X2)
    rows = _rows(n)
    assert len(rows) == 1
    # 10 * s0 - 20 * s1 = 0
    assert _oriented(rows[0], "l0") == pytest.approx({"l0": 10.0, "l1": -20.0})
    assert rows[0]["rhs"] == pytest.approx(0.0)


def test_radial_network_has_no_cycle_constraint():
    n = _network(snapshots=2)
    _line(n, "l0", "b0", "b1", x=X1)
    _line(n, "l1", "b1", "b2", x=X2)
    # 2 branches - 3 buses + 1 = 0 cycles
    assert _rows(n) == []


def test_dc_cycle_uses_resistance():
    n = _network(snapshots=1, carrier="DC")
    _line(n, "l0", "b0", "b1", r=X1, x=999.0)
    _line(n, "l1", "b1", "b2", r=X2, x=5.0)
    _line(n, "l2", "b2", "b0", r=X3, x=1.0)
    rows = _rows(n)
    assert len(rows) == 1
    # 1e5 * r / 144400 = 10, 20, 30; x plays no role
    assert _oriented(rows[0], "l0") == pytest.approx(
        {"l0": 10.0, "l1": 20.0, "l2": 30.0}
    )


def _transformer_cycle(snapshots=2, **kwargs):
    n = _network(snapshots=snapshots)
    n.add("Transformer", "t", bus0="b0", bus1="b1", x=0.1, s_nom=100.0, **kwargs)
    _line(n, "l1", "b1", "b2", x=X1)
    _line(n, "l2", "b2", "b0", x=X2)
    return n


@pytest.mark.parametrize("shift", [30.0, -15.0])
def test_fixed_phase_shift_enters_as_constant_in_radians(shift):
    rows = _rows(_transformer_cycle(phase_shift=shift))
    assert len(rows) == 2
    for row in rows:
        # transformer: x_pu = 0.1 / 100 = 1e-3, coefficient 1e5 * 1e-3 = 100
        assert _oriented(row, "t") == pytest.approx(
            {"t": 100.0, "l1": 10.0, "l2": 20.0}
        )
        direction = np.sign(_by_component(row)["t"])
        # 100*s_t + 10*s_1 + 20*s_2 + 1e5 * shift*pi/180 = 0
        # so rhs = -1e5 * shift * pi / 180 (times the cycle direction)
        assert row["rhs"] * direction == pytest.approx(-1e5 * shift * np.pi / 180)


def test_optimisable_phase_shift_is_a_per_snapshot_variable():
    n = _transformer_cycle(phase_shift_min=-10.0, phase_shift_max=10.0)
    rows = _rows(n)
    assert len(rows) == 2
    shift_keys = []
    for row in rows:
        flows = {
            k: v
            for k, v in row["terms"].items()
            if k[0] in ("Line-s", "Transformer-s")
        }
        others = {k: v for k, v in row["terms"].items() if k not in flows}
        assert len(flows) == 3
        assert len(others) == 1
        ((key, coeff),) = others.items()
        flow_t = next(v for k, v in flows.items() if k[1] == "t")
        flow_key = next(k for k in flows if k[1] == "t")
        assert key[1] == "t"
        assert key[2] == flow_key[2]
        # C_lk multiplies both x*s and the phase shift, so the signs agree
        assert np.sign(coeff) == np.sign(flow_t)
        # the shift is a variable, so no constant remains
        assert row["rhs"] == pytest.approx(0.0)
        shift_keys.append(key)
    assert len(set(shift_keys)) == 2


@pytest.mark.parametrize("method", ["bfs-refined", "paton"])
def test_meshed_network_rows_form_a_cycle_basis(method):
    n = _network(buses=4, snapshots=1)
    branches = {
        "l0": ("b0", "b1", X1),
        "l1": ("b1", "b2", X2),
        "l2": ("b2", "b3", X3),
        "l3": ("b3", "b0", X1),
        "l4": ("b0", "b2", X2),
    }
    for name, (bus0, bus1, x) in branches.items():
        _line(n, name, bus0, bus1, x=x)
    rows = _rows(n, cycle_basis_method=method)
    # 5 branches - 4 buses + 1 = 2 independent cycles
    assert len(rows) == 2
    matrix = []
    for row in rows:
        coeffs = _by_component(row)
        cycle = []
        balance = dict.fromkeys(["b0", "b1", "b2", "b3"], 0.0)
        for name, (bus0, bus1, x) in branches.items():
            # C_lk = coefficient / (1e5 * x / 144400)
            c = coeffs.get(name, 0.0) / (1e5 * x / 144400)
            assert min(abs(c - v) for v in (-1, 0, 1)) < 1e-6
            balance[bus0] -= c
            balance[bus1] += c
            cycle.append(c)
        # a closed cycle enters and leaves every bus equally often
        assert list(balance.values()) == pytest.approx([0.0] * 4, abs=1e-6)
        assert row["rhs"] == pytest.approx(0.0)
        matrix.append(cycle)
    assert np.linalg.matrix_rank(np.array(matrix)) == 2


def test_only_requested_snapshots_are_constrained():
    n = _triangle(snapshots=3)
    rows = _rows(n, sns=n.snapshots[:1])
    # 1 cycle * 1 requested snapshot = 1 row
    assert len(rows) == 1
    assert {key[2] for key in rows[0]["terms"]} == {0}


def test_investment_periods_keep_cycles_separate():
    n = _network(snapshots=2)
    n.investment_periods = pd.Index([2020, 2030])
    _line(n, "l0", "b0", "b1", x=X1, build_year=2000, lifetime=100)
    _line(n, "l1", "b1", "b2", x=X2, build_year=2000, lifetime=100)
    _line(n, "l2", "b2", "b0", x=X3, build_year=2030, lifetime=100)
    rows = _rows(n, multi=True)
    # the cycle only exists in 2030: 1 cycle * 2 snapshots of that period
    assert len(rows) == 2
    for row in rows:
        assert _oriented(row, "l0") == pytest.approx(
            {"l0": 10.0, "l1": 20.0, "l2": 30.0}
        )

# LOOKS WRONG: reference [3] gives DOI 10.1016/j.epsr.2020.106908, I would expect 10.1016/j.epsr.2017.12.034, because the cited article is in volume 158 from 2018 and the stated DOI is of a 2020 series.
# LOOKS WRONG: Link is listed as a passive branch component to which KVL applies, I would expect only Line and Transformer, because a Link is a controllable branch whose flow is not set by impedance.
# NOT SETTLED: the equation gives phase shifts in radians but not the unit of the inputs or the optimised variable; are phase_shift_min, phase_shift_max and the decision variable in degrees or radians?
