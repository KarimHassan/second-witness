import pytest

from akkudoktoreos.devices.appliancehistory import touched_orders

# The documentation does not say how "all orders" is encoded in the int
# (count, bit mask, ...). These tests therefore compare results with each other
# and hold for either a count or a bit mask of the touched orders.


def test_no_runs_touch_no_order():
    # no known runs, 0 unknown runs: touched = {} -> 0 as a count or a mask
    assert touched_orders([], 0, set()) == 0


def test_possible_orders_without_unknown_run_are_not_touched():
    # 0 unknown runs, so no run can have served 0, 1 or 2: touched = {} -> 0
    assert touched_orders([], 0, {0, 1, 2}) == 0


def test_known_run_touches_something():
    # touched = {0}: one order, so the result cannot be the empty value 0
    assert touched_orders([{0}], 0, set()) > 0


def test_every_candidate_of_an_ambiguous_run_is_touched():
    # one run may have served 0 or 1: touched = {0} | {1} = {0, 1}
    # two unambiguous runs serving 0 and 1 also give {0, 1}
    assert touched_orders([{0, 1}], 0, set()) == touched_orders([{0}, {1}], 0, set())


def test_ambiguous_run_touches_more_than_a_single_order():
    # {0, 1} is a strict superset of {0}: count 2 > 1, mask 0b11 > 0b01
    assert touched_orders([{0, 1}], 0, set()) > touched_orders([{0}], 0, set())


def test_overlapping_runs_give_the_union():
    # {0, 1} | {1, 2} = {0, 1, 2}
    assert touched_orders([{0, 1}, {1, 2}], 0, set()) == touched_orders(
        [{0}, {1}, {2}], 0, set()
    )


def test_order_shared_by_runs_is_listed_once():
    # {0} | {0} = {0}
    assert touched_orders([{0}, {0}], 0, set()) == touched_orders([{0}], 0, set())


def test_sequence_order_of_runs_is_irrelevant():
    # {0} | {1, 2} = {1, 2} | {0} = {0, 1, 2}
    assert touched_orders([{0}, {1, 2}], 0, set()) == touched_orders(
        [{1, 2}, {0}], 0, set()
    )


@pytest.mark.parametrize("unknown", [1, 2, 5])
def test_unknown_runs_touch_every_possible_order(unknown):
    # each of 0, 1, 2 may have been served by an unknown run: touched = {0, 1, 2}
    assert touched_orders([], unknown, {0, 1, 2}) == touched_orders(
        [{0, 1, 2}], 0, set()
    )


def test_known_and_unknown_runs_are_combined():
    # known {0} | possible for the unknown run {1, 2} = {0, 1, 2}
    assert touched_orders([{0}], 1, {1, 2}) == touched_orders(
        [{0, 1, 2}], 0, set()
    )


def test_possible_order_already_known_is_not_listed_twice():
    # known {0, 1} | possible {1} = {0, 1}
    assert touched_orders([{0, 1}], 1, {1}) == touched_orders([{0, 1}], 0, set())


# LOOKS WRONG: "Return all orders" with return type int, I would expect a set of orders or a stated encoding (or "number of orders"), because a plain int does not say which orders are meant.
# NOT SETTLED: the meaning of the returned int; is it the number of touched orders, a bit mask of their indices, or something else?
