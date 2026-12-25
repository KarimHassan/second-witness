import numpy as np

from cellsim.cell.engine import fresh_cycle_state


def test_returns_numpy_array():
    # documented return annotation: np.ndarray
    assert isinstance(fresh_cycle_state(), np.ndarray)


def test_holds_cycle_variables():
    state = fresh_cycle_state()
    # "cycle variables": at least 1 element
    assert state.size >= 1


def test_variables_are_finite_real_numbers():
    state = fresh_cycle_state()
    assert np.issubdtype(state.dtype, np.number) or state.dtype == np.bool_
    assert not np.iscomplexobj(state)
    assert np.all(np.isfinite(state))


def test_every_call_gives_the_same_early_g1_state():
    first = fresh_cycle_state()
    second = fresh_cycle_state()
    # same fixed reset (gs=1) each time, so second == first
    np.testing.assert_array_equal(second, first)


def test_changing_a_returned_state_does_not_change_the_next_reset():
    first = fresh_cycle_state()
    expected = first.copy()
    # flip or shift every element so that each one differs from the reset value
    if first.dtype == np.bool_:
        first[...] = ~first
    else:
        first[...] = first + 1
    # the next reset must still be the early-G1 values, not the edited ones
    np.testing.assert_array_equal(fresh_cycle_state(), expected)


# NOT SETTLED: the returned values, length, order and units are not given, so their correctness is untested; what is each element of resetForNewCycle(gs=1), in order, and its value?
# NOT SETTLED: "gs=1" is not defined; what does gs stand for, and which variables depend on it?
