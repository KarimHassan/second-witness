import numpy as np

from cellsim.cell.engine import fresh_cycle_state


def test_returns_nonempty_ndarray():
    # The signature promises np.ndarray; "cycle variables" means it holds at least one value.
    state = fresh_cycle_state()
    assert isinstance(state, np.ndarray)
    assert state.size > 0  # at least 1 variable


def test_values_are_real_numbers():
    # State variables are numeric whatever their order or scale (not objects, strings or complex).
    state = fresh_cycle_state()
    assert state.dtype.kind in "biuf"  # bool, int, unsigned int or float


def test_values_are_finite():
    # A starting state for a new cycle cannot contain NaN or infinity.
    state = fresh_cycle_state()
    assert np.all(np.isfinite(state))


def test_repeated_calls_give_same_state():
    # A reset takes no input here, so it defines one early-G1 state.
    first = fresh_cycle_state()
    second = fresh_cycle_state()
    assert first.shape == second.shape
    np.testing.assert_array_equal(first, second)  # first - second = 0


def test_each_call_returns_independent_array():
    # "fresh" state: changing one cell's variables must not change the next reset.
    first = fresh_cycle_state()
    expected = first.copy()
    first[...] = np.logical_not(expected)  # differs everywhere: nonzero -> 0, zero -> 1
    second = fresh_cycle_state()
    assert not np.shares_memory(first, second)
    np.testing.assert_array_equal(second, expected)  # unchanged original values


# NOT SETTLED: The array's length, variable order, values and units are not given (only a reference to the prototype's resetForNewCycle(gs=1)); what is each element and its early-G1 value?
