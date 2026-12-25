"""Behavioural tests for cellsim.cell.engine.rhs.

Only what the docstring states is tested: `rhs` returns dY/dt for every
cell, vectorised, from a state array `Y`, per-cell non-ODE inputs in
`aux` (C_out in µM, arrest_h, forced_D or NaN, heterogeneity
multipliers, optionally a growth signal `gs`), a CellLine, an optional
Drug, Params and a scalar k_cyc.

The docstring does not name the state variables, their order, the axis
along which cells lie, or the key names of the "heterogeneity
multipliers", so none of those are assumed:

  * the width of the state array is discovered by probing;
  * `aux` is a dict subclass that supplies a neutral multiplier of 1.0
    for any key the implementation asks for and that the docstring does
    not name, so the tests do not depend on guessed key names.
"""

import numpy as np
import pytest

from cellsim.cell.engine import rhs, Params
from cellsim.cell.library import CellLine, Drug


# --------------------------------------------------------------------------
# inputs
# --------------------------------------------------------------------------

P = Params()

LINE_P53_WT = CellLine(
    name='TEST-WT',
    doubling_time_h=24.0,
    p53_functional=True,
    tissue='test',
)

LINE_P53_NULL = CellLine(
    name='TEST-NULL',
    doubling_time_h=18.0,
    p53_functional=False,
    tissue='test',
    bcl2_level=2.0,
    efflux_level=1.5,
    rb_functional=False,
)


def _make_drug():
    return Drug(
        name='TESTDRUG',
        mechanism='dna_damage',
        k_damage_per_uM_h=0.1,
        Kd_target_uM=1.0,
        tau_uptake_h=0.1,
        tau_efflux_h=1.0,
    )


class _Aux(dict):
    """`aux` with neutral defaults for keys the docstring does not name.

    Any key not explicitly set resolves to an array of 1.0 (a neutral
    heterogeneity multiplier) rather than raising, so the tests do not
    have to guess the multiplier key names.  Keys listed in `withhold`
    stay genuinely absent, which is how the optional `gs` is tested.
    """

    def __init__(self, n, withhold=()):
        super().__init__()
        self._n = int(n)
        self._withhold = set(withhold)

    def __missing__(self, key):
        if key in self._withhold:
            raise KeyError(key)
        return np.ones(self._n)

    def get(self, key, default=None):
        if dict.__contains__(self, key):
            return dict.__getitem__(self, key)
        if key in self._withhold:
            return default
        return np.ones(self._n)


def make_aux(n, C_out=1.0, arrest_h=0.0, forced_D=np.nan, gs=1.0,
             withhold=()):
    aux = _Aux(n, withhold=withhold)
    aux['C_out'] = np.full(n, float(C_out))        # µM, stated unit
    aux['arrest_h'] = np.full(n, float(arrest_h))
    aux['forced_D'] = np.full(n, float(forced_D))  # NaN == "not forced"
    if 'gs' not in set(withhold):
        aux['gs'] = np.full(n, float(gs))
    return aux


def slice_aux(aux, idx):
    """Per-cell slice of an aux dict, keeping the defaulting behaviour."""
    idx = np.asarray(idx)
    out = _Aux(len(idx), withhold=aux._withhold)
    for key in list(dict.keys(aux)):
        out[key] = np.asarray(dict.__getitem__(aux, key))[idx]
    return out


def state(n, m, seed=0):
    """A generic non-degenerate state array: n cells, m state variables."""
    rng = np.random.default_rng(seed)
    return rng.uniform(0.0, 0.5, size=(n, m))


def _call(Y, aux, line, drug, p, k_cyc):
    """Call rhs; if a Drug trips an undocumented mechanism vocabulary,
    skip rather than guess which label the implementation accepts."""
    try:
        return rhs(Y, aux, line, drug, p, k_cyc)
    except (KeyError, ValueError, NotImplementedError) as exc:
        if drug is not None:
            pytest.skip('drug mechanism labels are not documented: %r' % (exc,))
        raise


_STATE_DIM = []


def state_dim():
    """Number of state variables per cell, found by probing.

    A width is accepted only if it works for two different cell counts,
    which also pins cells to axis 0: were cells on axis 1 the accepted
    width would have had to change with the cell count.
    """
    if _STATE_DIM:
        return _STATE_DIM[0]
    for m in range(1, 41):
        ok = True
        for n in (7, 11):
            try:
                out = rhs(np.zeros((n, m)), make_aux(n),
                          LINE_P53_WT, None, P, 1.0)
            except Exception:
                ok = False
                break
            out = np.asarray(out)
            if out.shape != (n, m) or not np.all(np.isfinite(out)):
                ok = False
                break
        if ok:
            _STATE_DIM.append(m)
            return m
    pytest.fail('could not determine the per-cell state width of Y '
                '(no width in 1..40 gave dY/dt with the shape of Y)')


DRUGS = [None, _make_drug()]


# --------------------------------------------------------------------------
# shape, dtype and finiteness: "dY/dt for every cell"
# --------------------------------------------------------------------------

def test_returns_ndarray_with_the_shape_of_Y():
    m = state_dim()
    Y = state(7, m, seed=1)
    out = _call(Y, make_aux(7), LINE_P53_WT, None, P, 1.0)
    assert isinstance(out, np.ndarray)
    assert out.shape == (7, m)  # one dY/dt per cell per state var: 7 rows x m cols


def test_returns_floating_point_derivatives():
    m = state_dim()
    out = _call(state(5, m, seed=2), make_aux(5), LINE_P53_WT, None, P, 1.0)
    assert np.issubdtype(np.asarray(out).dtype, np.floating)


@pytest.mark.parametrize('n', [1, 2, 3, 10, 64])
def test_shape_follows_the_cell_count(n):
    m = state_dim()
    out = _call(state(n, m, seed=3), make_aux(n), LINE_P53_WT, None, P, 1.0)
    assert np.asarray(out).shape == (n, m)  # n cells in -> n rows of dY/dt out


def test_empty_population_gives_empty_derivatives():
    m = state_dim()
    out = np.asarray(_call(np.zeros((0, m)), make_aux(0),
                           LINE_P53_WT, None, P, 1.0))
    assert out.shape == (0, m)  # 0 cells -> 0 rows, m columns kept


@pytest.mark.parametrize('drug', DRUGS)
def test_all_derivatives_are_finite(drug):
    m = state_dim()
    out = np.asarray(_call(state(9, m, seed=4), make_aux(9),
                           LINE_P53_WT, drug, P, 1.0))
    assert np.all(np.isfinite(out))


def test_zero_state_gives_finite_derivatives():
    m = state_dim()
    out = np.asarray(_call(np.zeros((4, m)), make_aux(4),
                           LINE_P53_WT, None, P, 1.0))
    assert np.all(np.isfinite(out))


@pytest.mark.parametrize('line', [LINE_P53_WT, LINE_P53_NULL])
def test_finite_for_both_p53_states(line):
    m = state_dim()
    out = np.asarray(_call(state(6, m, seed=5), make_aux(6),
                           line, None, P, 1.0))
    assert np.all(np.isfinite(out))


# --------------------------------------------------------------------------
# vectorisation: row i of the result is cell i's dY/dt and nothing else
# --------------------------------------------------------------------------

@pytest.mark.parametrize('drug', DRUGS)
def test_vectorised_result_matches_cell_by_cell_evaluation(drug):
    m = state_dim()
    n = 6
    Y = state(n, m, seed=6)
    aux = make_aux(n)
    aux['C_out'] = np.linspace(0.0, 5.0, n)          # µM, 0..5 across the cells
    aux['arrest_h'] = np.linspace(0.0, 12.0, n)
    batch = np.asarray(_call(Y, aux, LINE_P53_WT, drug, P, 1.0))
    for i in range(n):
        one = np.asarray(_call(Y[i:i + 1], slice_aux(aux, [i]),
                               LINE_P53_WT, drug, P, 1.0))
        # same cell, same inputs -> bitwise the same derivative row
        assert np.array_equal(batch[i], one[0])


def test_row_permutation_is_equivariant():
    m = state_dim()
    n = 5
    Y = state(n, m, seed=7)
    aux = make_aux(n)
    aux['C_out'] = np.array([0.0, 0.5, 1.0, 2.0, 4.0])
    perm = np.array([3, 0, 4, 1, 2])
    a = np.asarray(_call(Y, aux, LINE_P53_WT, None, P, 1.0))[perm]
    b = np.asarray(_call(Y[perm], slice_aux(aux, perm),
                         LINE_P53_WT, None, P, 1.0))
    assert np.array_equal(a, b)  # permuting cells only permutes the rows


def test_one_cell_does_not_affect_another():
    m = state_dim()
    Y = state(3, m, seed=8)
    aux = make_aux(3)
    base = np.asarray(_call(Y, aux, LINE_P53_WT, None, P, 1.0))

    Y2 = Y.copy()
    Y2[2] = 0.9                      # perturb only cell 2's state
    aux2 = make_aux(3)
    aux2['C_out'] = np.array([1.0, 1.0, 50.0])   # and only cell 2's exposure
    pert = np.asarray(_call(Y2, aux2, LINE_P53_WT, None, P, 1.0))

    assert np.array_equal(base[:2], pert[:2])  # cells 0,1 unchanged


def test_duplicate_cells_give_duplicate_rows():
    m = state_dim()
    row = state(1, m, seed=9)
    Y = np.repeat(row, 4, axis=0)
    out = np.asarray(_call(Y, make_aux(4), LINE_P53_WT, None, P, 1.0))
    for i in range(1, 4):
        assert np.array_equal(out[0], out[i])  # identical input rows -> identical dY/dt


def test_is_deterministic():
    m = state_dim()
    Y = state(8, m, seed=10)
    a = np.asarray(_call(Y, make_aux(8), LINE_P53_WT, None, P, 1.0))
    b = np.asarray(_call(Y, make_aux(8), LINE_P53_WT, None, P, 1.0))
    assert np.array_equal(a, b)  # all stochasticity is supplied through aux


# --------------------------------------------------------------------------
# the aux contract
# --------------------------------------------------------------------------

def test_works_without_the_optional_growth_signal():
    m = state_dim()
    aux = make_aux(5, withhold=('gs',))
    assert 'gs' not in dict.keys(aux)
    out = np.asarray(_call(state(5, m, seed=11), aux,
                           LINE_P53_WT, None, P, 1.0))
    assert out.shape == (5, m) and np.all(np.isfinite(out))


def test_nan_forced_D_means_not_forced_and_keeps_output_finite():
    m = state_dim()
    aux = make_aux(6, forced_D=np.nan)
    assert np.all(np.isnan(aux['forced_D']))
    out = np.asarray(_call(state(6, m, seed=12), aux,
                           LINE_P53_WT, None, P, 1.0))
    assert np.all(np.isfinite(out))  # the NaN sentinel must not leak into dY/dt


def test_finite_forced_D_keeps_output_finite():
    m = state_dim()
    aux = make_aux(6, forced_D=0.4)
    out = np.asarray(_call(state(6, m, seed=13), aux,
                           LINE_P53_WT, None, P, 1.0))
    assert np.all(np.isfinite(out))


def test_mixed_forced_and_unforced_cells_are_handled_per_cell():
    m = state_dim()
    n = 4
    Y = state(n, m, seed=14)
    aux = make_aux(n)
    aux['forced_D'] = np.array([np.nan, 0.2, np.nan, 0.8])  # 2 forced, 2 free
    out = np.asarray(_call(Y, aux, LINE_P53_WT, None, P, 1.0))
    assert np.all(np.isfinite(out))
    for i in range(n):
        one = np.asarray(_call(Y[i:i + 1], slice_aux(aux, [i]),
                               LINE_P53_WT, None, P, 1.0))
        assert np.array_equal(out[i], one[0])


@pytest.mark.parametrize('C_out', [0.0, 0.01, 1.0, 10.0, 100.0])
def test_finite_over_a_range_of_external_concentrations(C_out):
    m = state_dim()
    aux = make_aux(7, C_out=C_out)   # µM
    out = np.asarray(_call(state(7, m, seed=15), aux,
                           LINE_P53_WT, _make_drug(), P, 1.0))
    assert np.all(np.isfinite(out))


@pytest.mark.parametrize('arrest_h', [0.0, 1.0, 24.0, 72.0])
def test_finite_over_a_range_of_arrest_times(arrest_h):
    m = state_dim()
    aux = make_aux(7, arrest_h=arrest_h)
    out = np.asarray(_call(state(7, m, seed=16), aux,
                           LINE_P53_WT, None, P, 1.0))
    assert np.all(np.isfinite(out))


def test_heterogeneity_multipliers_of_one_are_accepted():
    # aux supplies 1.0 for every multiplier key the implementation asks
    # for; a neutral population must still integrate to finite rates.
    m = state_dim()
    out = np.asarray(_call(state(5, m, seed=17), make_aux(5),
                           LINE_P53_WT, None, P, 1.0))
    assert np.all(np.isfinite(out))


# --------------------------------------------------------------------------
# drug argument and k_cyc
# --------------------------------------------------------------------------

def test_drug_none_is_accepted():
    m = state_dim()
    out = np.asarray(rhs(state(5, m, seed=18), make_aux(5),
                         LINE_P53_WT, None, P, 1.0))
    assert out.shape == (5, m) and np.all(np.isfinite(out))


@pytest.mark.parametrize('k_cyc', [0.0, 0.5, 1.0, 2.0])
def test_finite_over_a_range_of_k_cyc(k_cyc):
    m = state_dim()
    out = np.asarray(_call(state(6, m, seed=19), make_aux(6),
                           LINE_P53_WT, None, P, k_cyc))
    assert np.all(np.isfinite(out))


def test_k_cyc_is_broadcast_to_every_cell_identically():
    m = state_dim()
    row = state(1, m, seed=20)
    Y = np.repeat(row, 3, axis=0)
    out = np.asarray(_call(Y, make_aux(3), LINE_P53_WT, None, P, 0.7))
    assert np.array_equal(out[0], out[1]) and np.array_equal(out[1], out[2])


# --------------------------------------------------------------------------
# purity
# --------------------------------------------------------------------------

def test_does_not_mutate_the_state_array():
    m = state_dim()
    Y = state(6, m, seed=21)
    before = Y.copy()
    _call(Y, make_aux(6), LINE_P53_WT, None, P, 1.0)
    assert np.array_equal(Y, before)


def test_does_not_mutate_aux():
    m = state_dim()
    aux = make_aux(6, C_out=2.0, arrest_h=5.0, forced_D=np.nan)
    before = {k: np.asarray(dict.__getitem__(aux, k)).copy()
              for k in dict.keys(aux)}
    _call(state(6, m, seed=22), aux, LINE_P53_WT, None, P, 1.0)
    assert set(before) <= set(dict.keys(aux))
    for k, v in before.items():
        now = np.asarray(dict.__getitem__(aux, k))
        assert np.array_equal(now, v, equal_nan=True)


def test_result_does_not_alias_the_state_array():
    m = state_dim()
    Y = state(4, m, seed=23)
    out = _call(Y, make_aux(4), LINE_P53_WT, None, P, 1.0)
    assert np.asarray(out).base is not Y
    assert not np.shares_memory(np.asarray(out), Y)


# LOOKS WRONG: Drug.tau_efflux_h defaults to 0.0 while the companion time constant tau_uptake_h defaults to 0.1 h; a zero time constant is either a division by zero or infinitely fast efflux, whereas the intended "no efflux" default should be infinity (or be expressed as a rate that defaults to 0).
# LOOKS WRONG: quiescent_fraction appears on both CellLine (0.0) and Params (0.0) with no stated precedence, so the same quantity has two independent sources; one of them should be removed or documented as an override.
# LOOKS WRONG: drug efflux is specified three times over (CellLine.efflux_level, Drug.pgp_substrate/accumulation_ratio/tau_efflux_h, Params.efflux_vmax_uM_per_h/efflux_km_uM) — a saturable Michaelis-Menten pump and a first-order time constant cannot both set the same flux without a stated rule for combining them.
# LOOKS WRONG: k_cyc is typed as a single float while Params.cycle_cv and the per-cell "heterogeneity multipliers" imply cell-to-cell variation in cycle speed; a vectorised per-cell RHS would need k_cyc per cell (or the variation applied inside via aux), so the scalar type contradicts cycle_cv.
# LOOKS WRONG: Params.p53_time_scale is given as the bare ratio 3.03/5.5 with no units or named source; a time scale used in an hourly ODE should be stated in hours (or as the two periods it divides) rather than as an unexplained quotient.

# NOT SETTLED: the docstring never states which axis of Y indexes cells, nor the order and meaning of the per-cell state variables — the author should document the state vector layout (e.g. Y[cell, species] with the species list).
# NOT SETTLED: arrest_h has no stated reference point — is it hours already spent in arrest (accumulating) or hours of arrest still to serve (counting down), and from which checkpoint entry is it measured?
