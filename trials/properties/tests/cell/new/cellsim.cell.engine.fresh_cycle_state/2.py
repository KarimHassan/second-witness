import numpy as np

from cellsim.cell.engine import fresh_cycle_state


def test_returns_numpy_array():
    # The signature states the return type is np.ndarray.
    assert isinstance(fresh_cycle_state(), np.ndarray)


def test_is_nonempty_one_dimensional_state_vector():
    # "cycle variables" (plural) for one cell: a flat, non-empty vector of them.
    state = fresh_cycle_state()
    assert state.ndim == 1  # one axis indexing the variables
    assert state.size > 0  # at least one variable


def test_values_are_finite_real_numbers():
    # A reset state is a starting point for simulation, so no NaN or infinity.
    state = fresh_cycle_state()
    assert np.isrealobj(state)
    assert np.all(np.isfinite(state))


def test_repeated_calls_give_the_same_state():
    # A reset to early G1 takes no inputs, so it describes one fixed state.
    np.testing.assert_array_equal(fresh_cycle_state(), fresh_cycle_state())


def test_each_call_returns_independent_memory():
    # "fresh": each new cycle gets its own state, not a shared buffer.
    first = fresh_cycle_state()
    second = fresh_cycle_state()
    assert first is not second
    assert not np.shares_memory(first, second)


def test_mutating_one_result_does_not_affect_later_calls():
    # "fresh": changes made while one cell cycles must not leak into the next reset.
    first = fresh_cycle_state()
    original = first.copy()
    first[...] = original + 1  # overwrite every entry in place
    np.testing.assert_array_equal(fresh_cycle_state(), original)


# NOT SETTLED: The documentation gives no length, order, names, units or early-G1 values of the cycle variables and only cites the prototype's resetForNewCycle(gs=1); what exact vector should be returned?
