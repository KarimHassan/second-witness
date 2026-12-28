import numpy as np
import pytest

import pypsa
from pypsa.optimization.constraints import define_kirchhoff_voltage_constraints

SCALE = 1e5  # documented impedance scaling
METHODS = ["bfs-refined", "paton"]


def make_network(n_buses, carrier="AC", snapshots=2):
    n = pypsa.Network()
    n.set_snapshots(range(snapshots))
    for i in range(n_buses):
        # v_nom = 1 kV, so ohmic and per-unit impedances coincide
        n.add("Bus", f"b{i}", v_nom=1.0, carrier=carrier)
    n.add("Generator", "gen", bus="b0", p_nom=10, marginal_cost=1)
    n.add("Load", "load", bus=f"b{n_buses - 1}", p_set=1)
    return n


def add_line(n, name, bus0, bus1, x=0.1, r=0.0, **kwargs):
    n.add("Line", name, bus0=bus0, bus1=bus1, x=x, r=r, s_nom=100, **kwargs)


def build_kvl(n, sns=None, method="bfs-refined", **model_kwargs):
    """Build the model, drop its KVL constraints and define them again."""
    m = n.optimize.create_model(**model_kwargs)
    for name in [c for c in m.constraints if "Kirchhoff" in c]:
        m.remove_constraints(name)
    before = set(m.constraints)
    define_kirchhoff_voltage_constraints(
        n, n.snapshots if sns is None else sns, cycle_basis_method=method
    )
    return m, [c for c in m.constraints if c not in before]


def extract_rows(n, m, new_names):
    """Return rows as (terms, rhs, sign); terms maps (var, component, snapshot)."""
    components = set(n.lines.index) | set(n.transformers.index) | set(n.links.index)
    lookup = {}
    for var_name in m.variables:
        for key, label in m.variables[var_name].labels.to_series().items():
            key = key if isinstance(key, tuple) else (key,)
            comp = next((k for k in key if k in components), None)
            snap = tuple(k for k in key if k != comp)
            lookup[label] = (var_name, comp, snap)

    rows = []
    for name in new_names:
        flat = m.constraints[name].flat
        for _, group in flat.groupby("labels"):
            terms = {}
            for var, coeff in zip(group["vars"], group["coeffs"]):
                if var == -1 or coeff == 0:
                    continue
                key = lookup[var]
                terms[key] = terms.get(key, 0.0) + coeff
            if terms:
                rows.append((terms, group["rhs"].iloc[0], group["sign"].iloc[0]))
    return rows


def by_component(terms):
    return {comp: coeff for (_, comp, _), coeff in terms.items()}


def triangle(x=(0.1, 0.2, 0.3), reverse_last=False):
    n = make_network(3)
    add_line(n, "L0", "b0", "b1", x=x[0])
    add_line(n, "L1", "b1", "b2", x=x[1])
    ends = ("b0", "b2") if reverse_last else ("b2", "b0")
    add_line(n, "L2", *ends, x=x[2])
    return n


@pytest.mark.parametrize("method", METHODS)
def test_triangle_coefficients_are_scaled_reactances(method):
    n = triangle()
    m, names = build_kvl(n, method=method)
    rows = extract_rows(n, m, names)
    assert len(rows) == 2  # 1 cycle * 2 snapshots
    snaps = set()
    for terms, rhs, sign in rows:
        coeffs = by_component(terms)
        assert set(coeffs) == {"L0", "L1", "L2"}
        orientation = np.sign(coeffs["L0"])
        # 1e5*0.1 = 1e4, 1e5*0.2 = 2e4, 1e5*0.3 = 3e4, all in the same direction
        assert orientation * coeffs["L0"] == pytest.approx(1e4)
        assert orientation * coeffs["L1"] == pytest.approx(2e4)
        assert orientation * coeffs["L2"] == pytest.approx(3e4)
        assert rhs == pytest.approx(0)  # no phase shift
        assert sign == "="
        row_snaps = {snap for (_, _, snap) in terms}
        assert len(row_snaps) == 1  # a row never mixes snapshots
        snaps |= row_snaps
    assert len(snaps) == 2


def test_reversed_branch_gets_opposite_sign():
    n = triangle(reverse_last=True)
    m, names = build_kvl(n)
    rows = extract_rows(n, m, names)
    assert len(rows) == 2
    for terms, _, _ in rows:
        coeffs = by_component(terms)
        orientation = np.sign(coeffs["L0"])
        assert orientation * coeffs["L1"] == pytest.approx(SCALE * 0.2)  # 2e4
        assert orientation * coeffs["L2"] == pytest.approx(-SCALE * 0.3)  # -3e4


@pytest.mark.parametrize("method", METHODS)
def test_radial_network_has_no_cycle_constraints(method):
    n = make_network(3)
    add_line(n, "L0", "b0", "b1")
    add_line(n, "L1", "b1", "b2")
    m, names = build_kvl(n, method=method)
    assert extract_rows(n, m, names) == []


def test_dc_network_uses_resistance():
    n = make_network(3, carrier="DC")
    add_line(n, "L0", "b0", "b1", x=7.0, r=0.4)
    add_line(n, "L1", "b1", "b2", x=8.0, r=0.5)
    add_line(n, "L2", "b2", "b0", x=9.0, r=0.6)
    m, names = build_kvl(n)
    rows = extract_rows(n, m, names)
    assert len(rows) == 2
    for terms, rhs, _ in rows:
        coeffs = by_component(terms)
        orientation = np.sign(coeffs["L0"])
        assert orientation * coeffs["L0"] == pytest.approx(4e4)  # 1e5*0.4
        assert orientation * coeffs["L1"] == pytest.approx(5e4)  # 1e5*0.5
        assert orientation * coeffs["L2"] == pytest.approx(6e4)  # 1e5*0.6
        assert rhs == pytest.approx(0)


@pytest.mark.parametrize("method", METHODS)
def test_two_cycles_form_independent_basis(method):
    n = make_network(4)
    x = {"L0": 0.1, "L1": 0.2, "L2": 0.3, "L3": 0.4, "L4": 0.5}
    ends = {
        "L0": ("b0", "b1"),
        "L1": ("b1", "b2"),
        "L2": ("b2", "b3"),
        "L3": ("b3", "b0"),
        "L4": ("b0", "b2"),
    }
    for name, (bus0, bus1) in ends.items():
        add_line(n, name, bus0, bus1, x=x[name])
    m, names = build_kvl(n, method=method)
    rows = extract_rows(n, m, names)
    assert len(rows) == 4  # (5 branches - 4 buses + 1) = 2 cycles, * 2 snapshots

    per_snapshot = {}
    for terms, rhs, _ in rows:
        coeffs = by_component(terms)
        # C = coefficient / (1e5 * x) must be -1, 0 or +1
        c = np.array([coeffs.get(k, 0.0) / (SCALE * x[k]) for k in x])
        assert np.all(np.isclose(np.abs(c), 1) | np.isclose(c, 0))
        # a cycle has zero net outflow at every bus
        for bus in n.buses.index:
            net = sum(
                c[i] * ((ends[k][0] == bus) - (ends[k][1] == bus))
                for i, k in enumerate(x)
            )
            assert net == pytest.approx(0)
        assert rhs == pytest.approx(0)
        snap = next(iter(terms))[2]
        per_snapshot.setdefault(snap, []).append(c)

    assert len(per_snapshot) == 2
    for cycles in per_snapshot.values():
        assert np.linalg.matrix_rank(np.array(cycles)) == 2


def test_parallel_lines_form_a_cycle():
    n = make_network(2)
    add_line(n, "L0", "b0", "b1", x=0.1)
    add_line(n, "L1", "b0", "b1", x=0.25)
    m, names = build_kvl(n)
    rows = extract_rows(n, m, names)
    assert len(rows) == 2
    for terms, _, _ in rows:
        coeffs = by_component(terms)
        orientation = np.sign(coeffs["L0"])
        assert orientation * coeffs["L0"] == pytest.approx(1e4)  # 1e5*0.1
        assert orientation * coeffs["L1"] == pytest.approx(-2.5e4)  # -1e5*0.25


def test_constraints_only_for_requested_snapshots():
    n = make_network(3, snapshots=3)
    add_line(n, "L0", "b0", "b1")
    add_line(n, "L1", "b1", "b2")
    add_line(n, "L2", "b2", "b0")
    m, names = build_kvl(n, sns=n.snapshots[:2])
    rows = extract_rows(n, m, names)
    assert len(rows) == 2  # 1 cycle * 2 requested snapshots out of 3
    snaps = {snap for terms, _, _ in rows for (_, _, snap) in terms}
    assert snaps == {(0,), (1,)}


def transformer_triangle(**transformer_kwargs):
    n = make_network(3)
    add_line(n, "L0", "b0", "b1", x=0.1)
    add_line(n, "L1", "b1", "b2", x=0.2)
    # s_nom = 1 MVA and tap ratio 1, so the per-unit reactance equals x
    n.add(
        "Transformer",
        "T0",
        bus0="b2",
        bus1="b0",
        x=0.5,
        s_nom=1,
        **transformer_kwargs,
    )
    return n


@pytest.mark.parametrize("shift", [10.0, -25.0])
def test_fixed_phase_shift_enters_as_constant(shift):
    n = transformer_triangle(phase_shift=shift)
    m, names = build_kvl(n)
    rows = extract_rows(n, m, names)
    assert len(rows) == 2
    for terms, rhs, _ in rows:
        coeffs = by_component(terms)
        assert set(coeffs) == {"L0", "L1", "T0"}
        orientation = np.sign(coeffs["T0"])
        assert orientation * coeffs["L0"] == pytest.approx(1e4)  # 1e5*0.1
        assert orientation * coeffs["L1"] == pytest.approx(2e4)  # 1e5*0.2
        assert orientation * coeffs["T0"] == pytest.approx(5e4)  # 1e5*0.5
        # 0.5*s_T + ... + phi = 0, so rhs / coeff_T = -phi[rad] / 0.5
        assert rhs / coeffs["T0"] == pytest.approx(-np.deg2rad(shift) / 0.5)


def test_optimisable_phase_shift_enters_as_variable():
    n = transformer_triangle(phase_shift_min=-30, phase_shift_max=30)
    m, names = build_kvl(n)
    rows = extract_rows(n, m, names)
    assert len(rows) == 2
    for terms, rhs, _ in rows:
        assert len(terms) == 4  # three flows and one phase shift variable
        flow = {
            comp: coeff
            for (var, comp, _), coeff in terms.items()
            if var in ("Line-s", "Transformer-s")
        }
        shift = [
            (comp, coeff, snap)
            for (var, comp, snap), coeff in terms.items()
            if var not in ("Line-s", "Transformer-s")
        ]
        assert len(shift) == 1
        comp, coeff, snap = shift[0]
        assert comp == "T0"
        assert {s for (_, _, s) in terms} == {snap}
        assert flow["T0"] / np.sign(flow["T0"]) == pytest.approx(5e4)  # 1e5*0.5
        # same direction as the flow term; per radian: 1/0.5 = 2,
        # per degree: (pi/180)/0.5 = 0.0349
        ratio = coeff / flow["T0"]
        assert np.isclose(ratio, 2.0) or np.isclose(ratio, np.pi / 180 / 0.5)
        assert rhs == pytest.approx(0)


def test_investment_periods_keep_cycles_separate():
    n = pypsa.Network()
    n.set_snapshots(range(2))
    n.investment_periods = [2030, 2040]
    for i in range(3):
        n.add("Bus", f"b{i}", v_nom=1.0)
    n.add("Generator", "gen", bus="b0", p_nom=10, marginal_cost=1)
    n.add("Load", "load", bus="b2", p_set=1)
    for name, bus0, bus1 in [("L0", "b0", "b1"), ("L1", "b1", "b2"), ("L2", "b2", "b0")]:
        add_line(n, name, bus0, bus1, build_year=2020, lifetime=100)
    # parallel to L0, exists only in 2040
    add_line(n, "L3", "b0", "b1", build_year=2040, lifetime=100)

    m, names = build_kvl(n, multi_investment_periods=True)
    rows = extract_rows(n, m, names)
    # 2030: 1 cycle * 2 snapshots; 2040: 2 cycles * 2 snapshots
    assert len(rows) == 6
    for terms, _, _ in rows:
        assert len({snap for (_, _, snap) in terms}) == 1
    new_line_snaps = {
        snap for terms, _, _ in rows for (_, comp, snap) in terms if comp == "L3"
    }
    assert len(new_line_snaps) == 2  # only the two snapshots of 2040


# LOOKS WRONG: "Applies to Line, Transformer, and Link (passive branch components)", I would expect only Line and Transformer, because Links are controllable branches whose flow is not set by impedance and have no x or r for the cycle sum.
# LOOKS WRONG: reference [3] is given as vol. 158, 2018 with DOI 10.1016/j.epsr.2020.106908, I would expect 10.1016/j.epsr.2017.12.034, because a 2020 DOI does not fit that 2018 article.
# NOT SETTLED: x_l and r_l are called "series reactance or resistance" without a unit or base, so are they in ohm, or per-unit values including transformer s_nom and tap ratio?
# NOT SETTLED: phase_shift_min and phase_shift_max are inputs while the equation uses radians, so is the optimisable phase shift decision variable expressed in degrees or in radians?
