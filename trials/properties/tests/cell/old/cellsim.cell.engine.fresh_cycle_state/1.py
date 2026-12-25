import numpy as np

from cellsim.cell.engine import fresh_cycle_state


def test_returns_numpy_array():
    # Stated by the signature: -> np.ndarray
    assert isinstance(fresh_cycle_state(), np.ndarray)


def test_repeated_calls_give_same_reset_state():
    # A reset to early G1 (gs=1) takes no inputs, so two resets give the same state
    first = fresh_cycle_state()
    second = fresh_cycle_state()
    np.testing.assert_array_equal(first, second)


def test_mutating_result_does_not_change_next_fresh_state():
    # "fresh": changes made to one returned state must not carry into the next one
    first = fresh_cycle_state()
    original = first.copy()
    first[...] = 12345  # arbitrary overwrite of every element
    np.testing.assert_array_equal(fresh_cycle_state(), original)


# NOT SETTLED: The documentation gives no variable names, order, array shape, initial values or units, only a reference to the prototype's resetForNewCycle(gs=1), so what exact array should be returned for early G1?
