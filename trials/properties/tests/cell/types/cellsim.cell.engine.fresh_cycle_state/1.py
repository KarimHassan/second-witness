import numpy as np

from cellsim.cell.engine import fresh_cycle_state


def test_returns_numpy_array():
    # Stated by the signature: -> np.ndarray
    assert isinstance(fresh_cycle_state(), np.ndarray)


def test_holds_cycle_variables():
    state = fresh_cycle_state()
    # "cycle variables": the array must hold at least one value
    assert state.size > 0


def test_variables_are_finite_real_numbers():
    state = np.asarray(fresh_cycle_state(), dtype=float)
    # A starting state must be usable as numbers: no NaN or inf
    assert np.all(np.isfinite(state))


def test_reset_is_repeatable():
    first = np.array(fresh_cycle_state(), copy=True)
    second = np.array(fresh_cycle_state(), copy=True)
    # A no-argument reset to early G1 gives the same state each time
    np.testing.assert_array_equal(first, second)


# NOT SETTLED: the documentation gives no length, variable order, units or early-G1 values, only a reference to the prototype's resetForNewCycle(gs=1), so these tests do not check correctness of the values; what are the expected variables and their values?
