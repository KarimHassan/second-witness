import numpy as np

from cellsim.cell.engine import fresh_cycle_state


def test_returns_numpy_array():
    # documented return annotation: np.ndarray
    assert isinstance(fresh_cycle_state(), np.ndarray)


def test_contains_cycle_variables():
    # "cycle variables": a non-empty set of finite real numbers
    state = fresh_cycle_state()
    assert state.size > 0
    assert np.isrealobj(state)
    assert np.all(np.isfinite(state.astype(float)))


def test_reset_is_repeatable():
    # no inputs, fixed reset point (early G1, gs=1): every call gives the same values
    first = fresh_cycle_state()
    second = fresh_cycle_state()
    np.testing.assert_array_equal(first, second)


def test_fresh_state_is_not_affected_by_mutating_an_earlier_one():
    # "fresh": changes made to one cell's state must not carry into a new one
    first = fresh_cycle_state()
    expected = first.copy()  # values before mutation
    first[...] = expected + 1  # expected + 1 differs from the reset values
    second = fresh_cycle_state()
    assert not np.shares_memory(first, second)
    np.testing.assert_array_equal(second, expected)


# NOT SETTLED: the variables, their order, units and early-G1 values are only referred to as the prototype's resetForNewCycle(gs=1), which was not provided, so correctness of the values is untested; what are they?
