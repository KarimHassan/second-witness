# Scope: the documentation does not define the state layout, the model equations, the
# aux multiplier names, or how to build CellLine and Params. These tests therefore check
# only structural properties. Passing them does NOT show that the biology, constants,
# units or numerical values of dY/dt are correct.
#
# Assumptions needed to call the function at all:
#   - CellLine() and Params() can be built from their defaults.
#   - Any aux key that rhs requires beyond the documented ones is a per-cell
#     heterogeneity multiplier, for which 1.0 is neutral.
# If inputs cannot be built, the tests fail with "SETUP" (unverified, not a proven defect).

import numpy as np
import pytest

from cellsim.cell import engine
from cellsim.cell.engine import rhs

N_CELLS = 2
K_CYC = 1.0 / 24.0


def _aux(n, extra):
    aux = {
        "C_out": np.zeros(n),
        "arrest_h": np.zeros(n),
        "forced_D": np.full(n, np.nan),  # NaN is the documented "not forced" value
    }
    aux.update({key: np.ones(n) for key in extra})  # neutral multiplier = 1.0
    return aux


def _setup():
    try:
        line = engine.CellLine()
        params = engine.Params()
    except Exception as exc:
        pytest.fail(f"SETUP: cannot build default CellLine/Params: {exc!r}")

    errors = []
    # The smallest accepted state width is used, trying both array orientations.
    for n_state in range(1, 65):
        for cell_axis in (1, 0):
            shape = (n_state, N_CELLS) if cell_axis == 1 else (N_CELLS, n_state)
            extra = set()
            for _ in range(32):
                try:
                    out = rhs(np.full(shape, 0.5), _aux(N_CELLS, extra), line, None, params, K_CYC)
                except KeyError as exc:
                    key = exc.args[0] if exc.args else None
                    if not isinstance(key, str) or key in extra:
                        errors.append(repr(exc))
                        break
                    extra.add(key)
                    continue
                except Exception as exc:
                    errors.append(repr(exc))
                    break
                if np.shape(out) == shape:
                    return line, params, n_state, cell_axis, extra
                errors.append(f"input shape {shape}, output shape {np.shape(out)}")
                break
    pytest.fail(f"SETUP: no accepted state layout found; last errors: {errors[-3:]}")


def _state(values_per_cell, n_state, cell_axis):
    # Row i of `base` is one cell; each state gets a slightly different positive value.
    base = np.array([v * np.linspace(0.8, 1.2, n_state) for v in values_per_cell])
    return base.T if cell_axis == 1 else base


def _call(Y, aux, line, params):
    return np.asarray(rhs(Y, aux, line, None, params, K_CYC), dtype=float)


def test_returns_one_finite_derivative_per_state_and_cell():
    line, params, n_state, axis, extra = _setup()
    Y = _state([0.4, 0.9], n_state, axis)
    out = _call(Y, _aux(2, extra), line, params)
    assert out.shape == Y.shape  # dY/dt has one entry for each entry of Y
    assert np.all(np.isfinite(out))  # ordinary positive state, so finite rates


def test_does_not_modify_state_or_aux():
    # An ODE right-hand side is re-evaluated by solvers, so it must not alter its inputs.
    line, params, n_state, axis, extra = _setup()
    Y = _state([0.4, 0.9], n_state, axis)
    aux = _aux(2, extra)
    Y_before = Y.copy()
    aux_before = {key: np.copy(value) for key, value in aux.items()}
    _call(Y, aux, line, params)
    np.testing.assert_array_equal(Y, Y_before)
    for key, value in aux_before.items():
        np.testing.assert_array_equal(aux[key], value)


def test_repeated_evaluation_gives_same_result():
    # dY/dt is determined by the arguments; no noise input is documented.
    line, params, n_state, axis, extra = _setup()
    Y = _state([0.4, 0.9], n_state, axis)
    first = _call(Y.copy(), _aux(2, extra), line, params).copy()
    second = _call(Y.copy(), _aux(2, extra), line, params)
    np.testing.assert_allclose(second, first, rtol=1e-12, atol=0)


def test_identical_cells_have_identical_derivatives():
    # Same state and same per-cell inputs must give the same rates.
    line, params, n_state, axis, extra = _setup()
    out = _call(_state([0.7, 0.7], n_state, axis), _aux(2, extra), line, params)
    np.testing.assert_allclose(
        np.take(out, 0, axis=axis), np.take(out, 1, axis=axis), rtol=1e-12, atol=0
    )


def test_each_cell_matches_its_single_cell_evaluation():
    # "For every cell (vectorised)": batching must not mix information between cells.
    line, params, n_state, axis, extra = _setup()
    Y = _state([0.3, 1.1], n_state, axis)
    aux = _aux(2, extra)
    batch = _call(Y.copy(), aux, line, params)
    for i in range(2):
        one_aux = {key: value[i : i + 1].copy() for key, value in aux.items()}
        alone = _call(np.take(Y, [i], axis=axis), one_aux, line, params)
        np.testing.assert_allclose(
            alone, np.take(batch, [i], axis=axis), rtol=1e-10, atol=1e-12
        )


def test_reordering_cells_reorders_derivatives():
    # A cell's rates do not depend on its position in the array.
    line, params, n_state, axis, extra = _setup()
    forward = _call(_state([0.3, 1.1], n_state, axis), _aux(2, extra), line, params)
    reverse = _call(_state([1.1, 0.3], n_state, axis), _aux(2, extra), line, params)
    np.testing.assert_allclose(reverse, np.flip(forward, axis=axis), rtol=1e-10, atol=1e-12)


def test_external_concentration_is_inert_without_a_drug():
    # With drug=None there is no compound whose concentration could act on a cell.
    line, params, n_state, axis, extra = _setup()
    Y = _state([0.4, 0.9], n_state, axis)
    low = _aux(2, extra)
    high = _aux(2, extra)
    high["C_out"] = np.full(2, 10.0)  # 10 µM versus 0 µM
    np.testing.assert_allclose(
        _call(Y.copy(), high, line, params),
        _call(Y.copy(), low, line, params),
        rtol=1e-12,
        atol=0,
    )

# NOT SETTLED: the state layout and equations are not given, so which variables, in what order and array orientation, does Y hold, and what equation and time unit govern each derivative?
# NOT SETTLED: the heterogeneity multiplier keys and the CellLine, Drug and Params fields are not named, so what are they, with what units and neutral values?
