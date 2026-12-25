import copy

import numpy as np
import pytest

from akkudoktoreos.devices.appliancehistory import touched_orders

# Scope: the documentation does not say how the returned int represents orders.
# These tests therefore do NOT verify the returned value for any non-empty history.
# Passing them is not evidence that the order calculation is correct.

CASES = [
    ([{0}], 0, {0, 1, 2}),
    ([{0}, {1, 2}], 0, {0, 1, 2}),
    ([{1}], 1, {0, 1, 2}),
    ([], 2, {0, 1, 2}),
]


@pytest.mark.parametrize("known, unknown, possible", CASES)
def test_returns_an_integer(known, unknown, possible):
    result = touched_orders(copy.deepcopy(known), unknown, set(possible))
    assert isinstance(result, (int, np.integer))


@pytest.mark.parametrize("known, unknown, possible", CASES)
def test_does_not_modify_inputs(known, unknown, possible):
    known_arg = copy.deepcopy(known)
    possible_arg = set(possible)
    touched_orders(known_arg, unknown, possible_arg)
    assert known_arg == known
    assert possible_arg == possible


@pytest.mark.parametrize("known, unknown, possible", CASES)
def test_same_inputs_give_same_result(known, unknown, possible):
    first = touched_orders(copy.deepcopy(known), unknown, set(possible))
    second = touched_orders(copy.deepcopy(known), unknown, set(possible))
    assert first == second


def test_no_past_runs_touches_no_orders():
    # 0 known runs + 0 unknown runs = no run could have served any order -> 0
    assert touched_orders([], 0, {0, 1, 2}) == 0


# LOOKS WRONG: the function is documented to "Return all orders" but is annotated "-> int"; I would expect a collection such as set[int], or a stated integer encoding, because one plain int does not identify several orders.
# NOT SETTLED: the meaning of the returned int; is it a count of orders, a bit mask (and if so, which bit is which order), or something else?
# NOT SETTLED: the roles of the arguments; does each set in `known` list one run's candidate or served orders, and does `unknown` count runs that may each have served any order in `possible`?
