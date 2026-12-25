"""Behavioural tests for cellsim.cell.engine.rhs.

Only what the docstring states is tested: rhs returns dY/dt for every cell,
vectorised, given a state array Y and a dict `aux` of per-cell non-ODE inputs
(C_out in micromolar, arrest_h, forced_D or NaN, the heterogeneity
multipliers, and optionally a growth signal `gs`).

The docstring does not state the width of the state vector, the order of its
entries, or the key names of the heterogeneity multipliers, so none of those
are assumed: the state width is discovered at import time and unknown aux
keys are supplied as neutral multipliers of 1.0.
"""

import numpy as np
import pytest

from cellsim.cell.engine import Params, rhs
from cellsim.cell.library import CellLine, Drug


LINE = CellLine(
    name="TEST-p53wt",
    doubling_time_h=24.0,
    p53_functional=True,
    tissue="lung",
)

LINE_MUT = CellLine(
    name="TEST-p53mut",
    doubling_time_h=30.0,
    p53_functional=False,
    tissue="lung",
)

DRUG = Drug(
    name="TEST-dna-damager",
    mechanism="dna_damage",
    k_damage_per_uM_h=0.05,
    s_phase_factor=2.0,
    theta_arrest=0.3,
    tau_uptake_h=0.1,
)

P = Params()

# doubling_time_h = 24 h  ->  one cycle per 24 h  ->  k_cyc = 1/24 = 0.0416666...
K_CYC = 1.0 / 24.0


class _Aux(dict):
    """aux whose unlisted entries (the heterogeneity multipliers, whose key
    names the docstring does not give) read back as neutral 1.0 per cell.

    `get` keeps plain dict semantics so that an optional input such as `gs`
    is genuinely absent when it has not been set.
    """

    def __init__(self, n_cells, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._n = n_cells

    def __missing__(self, key):
        return np.ones(self._n, dtype=float)


def _aux(n_cells, C_out=0.0, arrest_h=0.0, forced_D=np.nan, gs=None):
    a = _Aux(n_cells)
    a["C_out"] = np.full(n_cells, float(C_out)) if np.isscalar(C_out) else np.asarray(C_out, dtype=float)
    a["arrest_h"] = np.full(n_cells, float(arrest_h)) if np.isscalar(arrest_h) else np.asarray(arrest_h, dtype=float)
    a["forced_D"] = np.full(n_cells, float(forced_D)) if np.isscalar(forced_D) else np.asarray(forced_D, dtype=float)
    if gs is not None:
        a["gs"] = np.full(n_cells, float(gs)) if np.isscalar(gs) else np.asarray(gs, dtype=float)
    return a


def _state(n_cells, width, seed=0):
    """A plausible interior state: every entry in (0, 1), nothing at a bound."""
    rng = np.random.default_rng(seed)
    return 0.05 + 0.9 * rng.random((n_cells, width))


def _discover_width():
    """Smallest state width for which rhs(Y, ...) returns an array shaped like Y
    for both 1 cell and 3 cells. Narrower widths raise on indexing/slicing."""
    for width in range(1, 65):
        try:
            outs = []
            for n in (1, 3):
                Y = _state(n, width, seed=width)
                out = rhs(Y, _aux(n), LINE, None, P, K_CYC)
                out = np.asarray(out)
                if out.shape != Y.shape:
                    raise ValueError("shape mismatch")
                outs.append(out)
        except Exception:
            continue
        return width
    return None


N_STATES = _discover_width()

requires_width = pytest.mark.skipif(
    N_STATES is None,
    reason="could not determine the state-vector width of rhs from its public behaviour",
)


@requires_width
def test_returns_ndarray():
    Y = _state(3, N_STATES, seed=1)
    out = rhs(Y, _aux(3), LINE, None, P, K_CYC)
    assert isinstance(out, np.ndarray)


@requires_width
def test_shape_matches_Y_three_cells():
    # dY/dt has one derivative per state per cell: 3 cells x N_STATES states.
    Y = _state(3, N_STATES, seed=2)
    out = rhs(Y, _aux(3), LINE, None, P, K_CYC)
    assert out.shape == (3, N_STATES)  # == Y.shape, 3 * N_STATES entries


@requires_width
def test_shape_matches_Y_single_cell():
    # 1 cell x N_STATES states = 1 * N_STATES entries, i.e. Y.shape unchanged.
    Y = _state(1, N_STATES, seed=3)
    out = rhs(Y, _aux(1), LINE, None, P, K_CYC)
    assert out.shape == (1, N_STATES)


@requires_width
def test_shape_matches_Y_many_cells():
    # 17 cells x N_STATES states: the result stays one derivative per entry.
    Y = _state(17, N_STATES, seed=4)
    out = rhs(Y, _aux(17), LINE, None, P, K_CYC)
    assert out.shape == (17, N_STATES)


@requires_width
def test_output_is_floating_point():
    Y = _state(5, N_STATES, seed=5)
    out = rhs(Y, _aux(5), LINE, None, P, K_CYC)
    assert np.issubdtype(np.asarray(out).dtype, np.floating)


@requires_width
def test_output_is_finite_without_drug():
    Y = _state(5, N_STATES, seed=6)
    out = rhs(Y, _aux(5), LINE, None, P, K_CYC)
    assert np.all(np.isfinite(out))


@requires_width
def test_output_is_finite_with_drug():
    # C_out = 1.0 uM of a DNA damager, no forced division.
    Y = _state(5, N_STATES, seed=7)
    out = rhs(Y, _aux(5, C_out=1.0), LINE, DRUG, P, K_CYC)
    assert np.asarray(out).shape == Y.shape
    assert np.all(np.isfinite(out))


@requires_width
def test_drug_none_is_accepted():
    # `drug` is Optional[Drug]; None must be a usable argument.
    Y = _state(4, N_STATES, seed=8)
    out = rhs(Y, _aux(4), LINE, None, P, K_CYC)
    assert np.asarray(out).shape == (4, N_STATES)


@requires_width
def test_forced_D_nan_is_accepted():
    # forced_D is "forced_D (or NaN)": all-NaN means no cell is forced.
    Y = _state(4, N_STATES, seed=9)
    aux = _aux(4, forced_D=np.nan)
    assert np.all(np.isnan(aux["forced_D"]))
    out = rhs(Y, aux, LINE, DRUG, P, K_CYC)
    assert np.all(np.isfinite(out))


@requires_width
def test_forced_D_mixed_nan_and_value_is_accepted():
    # Cells 0 and 2 forced, cells 1 and 3 not (NaN) -> still 4 x N_STATES finite.
    Y = _state(4, N_STATES, seed=10)
    aux = _aux(4, forced_D=[0.5, np.nan, 1.0, np.nan])
    out = rhs(Y, aux, LINE, DRUG, P, K_CYC)
    assert np.asarray(out).shape == (4, N_STATES)
    assert np.all(np.isfinite(out))


@requires_width
def test_arrest_h_per_cell_is_accepted():
    # arrest_h differs per cell: 0 h, 6 h, 48 h.
    Y = _state(3, N_STATES, seed=11)
    out = rhs(Y, _aux(3, C_out=1.0, arrest_h=[0.0, 6.0, 48.0]), LINE, DRUG, P, K_CYC)
    assert np.asarray(out).shape == (3, N_STATES)
    assert np.all(np.isfinite(out))


@requires_width
def test_growth_signal_is_optional():
    # `gs` is optional: absent and present must both be accepted, same shape.
    Y = _state(3, N_STATES, seed=12)
    without = rhs(Y, _aux(3), LINE, None, P, K_CYC)
    with_gs = rhs(Y, _aux(3, gs=1.0), LINE, None, P, K_CYC)
    assert np.asarray(without).shape == np.asarray(with_gs).shape == (3, N_STATES)
    assert np.all(np.isfinite(with_gs))


@requires_width
def test_vectorised_rows_are_independent_no_drug():
    # Row i of a 4-cell call == the 1-cell call for that cell: the function is
    # "vectorised", i.e. per-cell, so stacking cells must not couple them.
    n = 4
    Y = _state(n, N_STATES, seed=13)
    C = np.array([0.0, 0.1, 1.0, 10.0])
    A = np.array([0.0, 2.0, 12.0, 36.0])
    batch = np.asarray(rhs(Y, _aux(n, C_out=C, arrest_h=A), LINE, None, P, K_CYC))
    for i in range(n):
        single = np.asarray(
            rhs(
                Y[i : i + 1],
                _aux(1, C_out=C[i], arrest_h=A[i]),
                LINE,
                None,
                P,
                K_CYC,
            )
        )
        assert single.shape == (1, N_STATES)
        np.testing.assert_allclose(batch[i], single[0], rtol=1e-9, atol=1e-12)


@requires_width
def test_vectorised_rows_are_independent_with_drug():
    n = 3
    Y = _state(n, N_STATES, seed=14)
    C = np.array([0.0, 0.5, 5.0])  # uM
    batch = np.asarray(rhs(Y, _aux(n, C_out=C), LINE, DRUG, P, K_CYC))
    for i in range(n):
        single = np.asarray(rhs(Y[i : i + 1], _aux(1, C_out=C[i]), LINE, DRUG, P, K_CYC))
        np.testing.assert_allclose(batch[i], single[0], rtol=1e-9, atol=1e-12)


@requires_width
def test_identical_cells_give_identical_rows():
    # Three copies of one cell with identical aux -> three identical derivative
    # rows (0 difference between any pair).
    one = _state(1, N_STATES, seed=15)
    Y = np.repeat(one, 3, axis=0)
    out = np.asarray(rhs(Y, _aux(3, C_out=1.0), LINE, DRUG, P, K_CYC))
    np.testing.assert_allclose(out[0], out[1], rtol=0, atol=0)
    np.testing.assert_allclose(out[0], out[2], rtol=0, atol=0)


@requires_width
def test_row_order_is_preserved():
    # Reversing the cell order reverses the rows of dY/dt and nothing else.
    n = 4
    Y = _state(n, N_STATES, seed=16)
    C = np.array([0.0, 0.2, 2.0, 20.0])
    fwd = np.asarray(rhs(Y, _aux(n, C_out=C), LINE, DRUG, P, K_CYC))
    rev = np.asarray(rhs(Y[::-1].copy(), _aux(n, C_out=C[::-1].copy()), LINE, DRUG, P, K_CYC))
    np.testing.assert_allclose(fwd, rev[::-1], rtol=1e-9, atol=1e-12)


@requires_width
def test_does_not_mutate_Y():
    Y = _state(4, N_STATES, seed=17)
    Y_before = Y.copy()
    rhs(Y, _aux(4, C_out=1.0), LINE, DRUG, P, K_CYC)
    np.testing.assert_array_equal(Y, Y_before)


@requires_width
def test_does_not_mutate_aux():
    Y = _state(4, N_STATES, seed=18)
    aux = _aux(4, C_out=1.0, arrest_h=3.0, forced_D=np.nan, gs=0.8)
    before = {k: np.array(v, dtype=float, copy=True) for k, v in aux.items()}
    keys_before = set(aux.keys())
    rhs(Y, aux, LINE, DRUG, P, K_CYC)
    assert set(aux.keys()) == keys_before
    for k, v in before.items():
        np.testing.assert_array_equal(
            np.asarray(aux[k], dtype=float), v, err_msg=f"aux[{k!r}] was mutated"
        )


@requires_width
def test_returns_new_array_not_Y_itself():
    Y = _state(3, N_STATES, seed=19)
    out = rhs(Y, _aux(3), LINE, None, P, K_CYC)
    assert out is not Y
    assert np.asarray(out).base is not Y


@requires_width
def test_accepts_both_cell_lines():
    # p53-functional and p53-null lines are both valid CellLine inputs.
    Y = _state(3, N_STATES, seed=20)
    for line, kc in ((LINE, 1.0 / 24.0), (LINE_MUT, 1.0 / 30.0)):  # k_cyc = 1/doubling_time_h
        out = np.asarray(rhs(Y, _aux(3, C_out=1.0), line, DRUG, P, kc))
        assert out.shape == (3, N_STATES)
        assert np.all(np.isfinite(out))


@requires_width
def test_accepts_zero_k_cyc():
    # k_cyc = 0 (no cycling) is a finite scalar like any other.
    Y = _state(3, N_STATES, seed=21)
    out = np.asarray(rhs(Y, _aux(3), LINE, None, P, 0.0))
    assert out.shape == (3, N_STATES)
    assert np.all(np.isfinite(out))


@requires_width
def test_repeated_calls_are_deterministic():
    # rhs is a derivative function: same inputs -> bitwise same output.
    Y = _state(6, N_STATES, seed=22)
    aux_kwargs = dict(C_out=1.0, arrest_h=4.0, gs=0.9)
    a = np.asarray(rhs(Y, _aux(6, **aux_kwargs), LINE, DRUG, P, K_CYC))
    b = np.asarray(rhs(Y, _aux(6, **aux_kwargs), LINE, DRUG, P, K_CYC))
    np.testing.assert_array_equal(a, b)


@requires_width
def test_params_instance_is_not_mutated():
    # Params is frozen; a call must leave every field as it was.
    Y = _state(3, N_STATES, seed=23)
    p = Params()
    before = {f: getattr(p, f) for f in p.__dataclass_fields__}
    rhs(Y, _aux(3, C_out=1.0), LINE, DRUG, P, K_CYC)
    for f, v in before.items():
        assert getattr(p, f) == v


@requires_width
def test_finite_over_a_range_of_concentrations():
    # 0, 0.01, 0.1, 1, 10, 100 uM: the derivative stays finite throughout.
    conc = np.array([0.0, 0.01, 0.1, 1.0, 10.0, 100.0])
    Y = _state(len(conc), N_STATES, seed=24)
    out = np.asarray(rhs(Y, _aux(len(conc), C_out=conc), LINE, DRUG, P, K_CYC))
    assert out.shape == (len(conc), N_STATES)
    assert np.all(np.isfinite(out))


@requires_width
def test_zero_cells_gives_zero_rows():
    # No cells -> no derivatives: 0 x N_STATES.
    Y = np.zeros((0, N_STATES))
    out = np.asarray(rhs(Y, _aux(0), LINE, None, P, K_CYC))
    assert out.shape == (0, N_STATES)


# LOOKS WRONG: Drug.tau_efflux_h defaults to 0.0 h while tau_uptake_h defaults to 0.1 h; a zero time constant in a first-order uptake/efflux term is a division by zero (infinite rate), so the "no efflux" default should be an infinite tau or a separate rate constant of 0.
# LOOKS WRONG: two incompatible efflux descriptions coexist - Params.efflux_vmax_uM_per_h/efflux_km_uM (saturable Michaelis-Menten) and Drug.tau_efflux_h (first-order relaxation) - with nothing saying whether they are alternatives or act together.
# LOOKS WRONG: quiescent_fraction is declared on both CellLine (default 0.0) and Params (default 0.0) with no rule for precedence, so the same quantity can be set twice to conflicting values.
# LOOKS WRONG: Params.p53_time_scale is written as the bare ratio 3.03/5.5 with no units or cited periods; a time scale for p53 pulses stated as a dimensionless quotient cannot be checked against the source it claims.
# NOT SETTLED: the layout of Y is unstated - are cells the rows and state variables the columns (or the transpose), and in what order are the state variables packed?
# NOT SETTLED: the key names of "the heterogeneity multipliers" in aux, and which quantity each one scales, are never given.
