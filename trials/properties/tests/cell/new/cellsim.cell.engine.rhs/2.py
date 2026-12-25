# These tests check only what the signature and docstring support: the call shape,
# one derivative per state per cell, cell-by-cell independence and no side effects.
# They do NOT check any equation, constant or unit, because none is documented.
# Passing them is not evidence that the biology or the numerics are correct.
# A SKIP means the inputs could not be built from the documentation. It is not a pass.

import inspect

import numpy as np
import pytest

from cellsim.cell import engine
from cellsim.cell.engine import rhs

# A prime larger than the state counts tried, so the cell and state axes cannot be confused.
N = 101
# Any ordinary positive cycling rate; no expected value depends on it.
K_CYC = 0.03
RTOL = 1e-10
ATOL = 1e-12


def _default_instance(class_name):
    """Return a ready-made or default-constructed instance, or skip."""
    cls = getattr(engine, class_name, None)
    if cls is None:
        pytest.skip(f"{class_name} is not available in cellsim.cell.engine")
    for value in vars(engine).values():
        candidates = value.values() if isinstance(value, dict) else [value]
        for candidate in candidates:
            if isinstance(candidate, cls):
                return candidate
    try:
        return cls()
    except TypeError as exc:
        pytest.skip(f"cannot build {class_name} from the documentation: {exc}")


def _make_aux():
    return {
        "C_out": np.linspace(0.1, 2.0, N),
        "arrest_h": np.zeros(N),
        "forced_D": np.full(N, np.nan),
    }


def _call(case, Y, aux):
    return np.asarray(rhs(Y, aux, case["line"], None, case["p"], K_CYC))


def _take(case, index):
    """Select or reorder cells in both Y and the per-cell inputs."""
    Y = np.take(case["Y"], index, axis=case["axis"]).copy()
    aux = {key: value[index].copy() for key, value in case["aux"].items()}
    return Y, aux


@pytest.fixture(scope="module")
def case():
    line = _default_instance("CellLine")
    p = _default_instance("Params")
    rng = np.random.default_rng(0)
    aux = _make_aux()
    last_error = None

    for n_states in range(2, 65):
        for axis, shape in ((0, (N, n_states)), (1, (n_states, N))):
            Y = rng.uniform(0.1, 0.9, size=shape)
            for _ in range(20):
                try:
                    out = np.asarray(rhs(Y.copy(), dict(aux), line, None, p, K_CYC))
                except KeyError as exc:
                    key = exc.args[0] if exc.args else None
                    last_error = exc
                    if not isinstance(key, str) or key in aux:
                        break
                    # The only undocumented keys are heterogeneity multipliers
                    # (and the optional gs); 1 is the neutral multiplier.
                    aux[key] = np.ones(N)
                    continue
                except (IndexError, ValueError, TypeError, AttributeError) as exc:
                    last_error = exc
                    break
                if out.shape == Y.shape:
                    return {"line": line, "p": p, "Y": Y, "aux": aux, "axis": axis}
                break

    pytest.skip(f"could not determine the state layout; last error: {last_error!r}")


def test_signature_matches_documentation():
    # Taken directly from the documented signature.
    names = list(inspect.signature(rhs).parameters)
    assert names == ["Y", "aux", "line", "drug", "p", "k_cyc"]


def test_returns_finite_derivative_for_every_state_and_cell(case):
    # dY/dt has one entry per entry of Y, whatever the model equations are.
    Y, aux = _take(case, np.arange(N))
    out = _call(case, Y, aux)
    assert out.shape == Y.shape
    assert np.all(np.isfinite(out))


def test_does_not_modify_its_inputs(case):
    # An ODE right-hand side reports a rate; it must not advance or edit the state.
    Y, aux = _take(case, np.arange(N))
    Y_before = Y.copy()
    aux_before = {key: value.copy() for key, value in aux.items()}
    _call(case, Y, aux)
    np.testing.assert_array_equal(Y, Y_before)
    for key, value in aux_before.items():
        np.testing.assert_array_equal(aux[key], value)


def test_repeated_calls_give_the_same_derivative(case):
    # dY/dt is a function of its arguments, and solvers re-evaluate it.
    first = _call(case, *_take(case, np.arange(N)))
    second = _call(case, *_take(case, np.arange(N)))
    np.testing.assert_allclose(second, first, rtol=RTOL, atol=ATOL)


def test_reordering_cells_reorders_the_derivative(case):
    # Vectorised per-cell calculation: a cell's position in the array has no meaning.
    order = np.random.default_rng(1).permutation(N)
    full = _call(case, *_take(case, np.arange(N)))
    shuffled = _call(case, *_take(case, order))
    expected = np.take(full, order, axis=case["axis"])
    np.testing.assert_allclose(shuffled, expected, rtol=RTOL, atol=ATOL)


def test_cell_derivative_does_not_depend_on_other_cells(case):
    # All non-ODE inputs are per cell, so evaluating a subset must give the same rows.
    index = np.arange(37)
    full = _call(case, *_take(case, np.arange(N)))
    subset = _call(case, *_take(case, index))
    expected = np.take(full, index, axis=case["axis"])
    np.testing.assert_allclose(subset, expected, rtol=RTOL, atol=ATOL)


def test_external_concentration_has_no_effect_without_a_drug(case):
    # With drug=None there is no compound for C_out to be a concentration of.
    Y, aux = _take(case, np.arange(N))
    aux["C_out"] = np.zeros(N)
    without = _call(case, Y, aux)
    Y, aux = _take(case, np.arange(N))
    aux["C_out"] = np.full(N, 10.0)
    with_value = _call(case, Y, aux)
    np.testing.assert_allclose(with_value, without, rtol=RTOL, atol=ATOL)


# NOT SETTLED: the layout of Y is not given; which axis is cells, and what are the state variables, their order, units and valid ranges?
# NOT SETTLED: the model inputs are only partly defined; what are the units of k_cyc and arrest_h, the meaning of forced_D and gs, and the names of the multiplier keys?
