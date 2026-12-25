import numpy as np
import pytest

from akkudoktoreos.devices.appliancehistory import touched_orders

# The documentation does not say how the int encodes a set of orders (for example
# a bit mask or a count). The tests therefore compare results with each other and
# use only properties that both of those encodings share.


def test_result_is_integer():
    result = touched_orders([{1, 2}], 0, set())
    # The signature declares an int.
    assert isinstance(result, (int, np.integer))


def test_no_runs_touches_nothing():
    # No past runs means no orders: bit mask 0, count 0.
    # "possible" is irrelevant because there is no run that could have served it.
    assert touched_orders([], 0, {1, 2, 3}) == 0


def test_touched_order_gives_positive_result():
    # One order may have been served, so the set is not empty under either encoding.
    assert touched_orders([{1}], 0, set()) > 0


def test_all_candidates_of_a_known_run_are_included():
    # A run that may have served 1 or 2 touches both, so each adds to the result.
    both = touched_orders([{1, 2}], 0, set())
    assert both > touched_orders([{1}], 0, set())
    assert both > touched_orders([{2}], 0, set())


def test_known_runs_are_combined_as_union():
    # {1} union {2, 3} = {1, 2, 3}
    assert touched_orders([{1}, {2, 3}], 0, set()) == touched_orders([{1, 2, 3}], 0, set())


def test_overlapping_orders_are_counted_once():
    # {1, 2} union {2, 3} = {1, 2, 3}; order 2 must not be counted twice.
    assert touched_orders([{1, 2}, {2, 3}], 0, set()) == touched_orders([{1, 2, 3}], 0, set())


def test_repeated_run_does_not_change_result():
    # {1, 4} union {1, 4} = {1, 4}
    assert touched_orders([{1, 4}, {1, 4}], 0, set()) == touched_orders([{1, 4}], 0, set())


def test_run_sequence_order_does_not_matter():
    # Set union is commutative.
    forward = touched_orders([{1}, {3, 5}, {2}], 0, set())
    backward = touched_orders([{2}, {3, 5}, {1}], 0, set())
    assert forward == backward


def test_disjoint_orders_add_up():
    # Disjoint sets: bit masks add without carry, and counts add too.
    # f({1, 2, 5}) = f({1, 2}) + f({5})
    expected = touched_orders([{1, 2}], 0, set()) + touched_orders([{5}], 0, set())
    assert touched_orders([{1, 2}, {5}], 0, set()) == expected


def test_possible_ignored_without_unknown_runs():
    # unknown = 0: only the known runs count, so the orders are {1}.
    assert touched_orders([{1}], 0, {2, 3}) == touched_orders([{1}], 0, set())


def test_one_unknown_run_may_have_served_any_possible_order():
    # One unknown run could have served 1, 2 or 3, so all three are "may have served".
    assert touched_orders([], 1, {1, 2, 3}) == touched_orders([{1, 2, 3}], 0, set())


def test_unknown_runs_are_combined_with_known_runs():
    # known {1} union possible {2, 3} = {1, 2, 3}
    assert touched_orders([{1}], 1, {2, 3}) == touched_orders([{1, 2, 3}], 0, set())


@pytest.mark.parametrize("unknown", [2, 3, 10])
def test_more_unknown_runs_add_no_further_orders(unknown):
    # One unknown run already makes every possible order a candidate.
    assert touched_orders([{1}], unknown, {2, 3}) == touched_orders([{1}], 1, {2, 3})


def test_possible_overlapping_known_is_counted_once():
    # {1, 2} union {2, 3} = {1, 2, 3}
    assert touched_orders([{1, 2}], 1, {2, 3}) == touched_orders([{1, 2, 3}], 0, set())


# NOT SETTLED: the return type is int although "all orders" are returned; is it a bit mask (bit i for order i), a count, or something else?
# NOT SETTLED: "unknown" is undocumented; is it the number of past runs with no recorded order, each able to serve any order in "possible" (as assumed here)?
