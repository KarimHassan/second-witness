import numpy as np
import pytest

from akkudoktoreos.devices.appliancehistory import touched_orders


def _union(known, unknown, possible):
    # "May have served": every order of any known run, plus every order an
    # unknown run could have served, if there is at least one unknown run.
    result = set()
    for run in known:
        result |= run
    if unknown > 0:
        result |= possible
    return result


@pytest.mark.parametrize(
    "known, unknown, possible",
    [
        ([{0}], 0, set()),  # union {0}: count 1, bitmask 1
        ([{1}, {3}], 0, set()),  # union {1,3}: count 2, bitmask 2+8=10
        ([{0, 2}, {2, 4}], 0, set()),  # union {0,2,4}: count 3, bitmask 1+4+16=21
        ([], 1, {2, 3}),  # union {2,3}: count 2, bitmask 4+8=12
        ([{0}], 2, {3, 5}),  # union {0,3,5}: count 3, bitmask 1+8+32=41
        ([{1, 2}], 1, {2, 6}),  # union {1,2,6}: count 3, bitmask 2+4+64=70
    ],
)
def test_result_encodes_the_union(known, unknown, possible):
    # The int return type allows a count or a bitmask of the orders.
    orders = _union(known, unknown, possible)
    count = len(orders)
    bitmask = sum(1 << order for order in orders)
    result = touched_orders(known, unknown, possible)
    assert isinstance(result, (int, np.integer))
    assert result in (count, bitmask)


def test_every_alternative_of_an_uncertain_run_is_included():
    # A run that may have served 1 or 4 touches both, like two runs serving one each.
    assert touched_orders([{1, 4}], 0, set()) == touched_orders([{1}, {4}], 0, set())


def test_unknown_run_touches_every_possible_order():
    # One unidentified run may have served any of 2, 3 or 5, so all three count.
    assert touched_orders([], 1, {2, 3, 5}) == touched_orders([{2}, {3}, {5}], 0, set())


def test_known_and_possible_orders_are_combined():
    # {0} from the known run plus {2, 3} from the unknown run.
    assert touched_orders([{0}], 1, {2, 3}) == touched_orders([{0, 2, 3}], 0, set())


def test_possible_ignored_without_unknown_runs():
    # With no unknown run, nothing could have served the possible orders.
    assert touched_orders([{1}], 0, {2, 3}) == touched_orders([{1}], 0, set())


def test_number_of_unknown_runs_does_not_add_orders():
    # One unknown run can already have served any possible order.
    assert touched_orders([{0}], 1, {1, 2, 3}) == touched_orders([{0}], 4, {1, 2, 3})


def test_order_of_runs_does_not_matter():
    # A union does not depend on the sequence of the runs.
    assert touched_orders([{0, 1}, {3}, {5}], 0, set()) == touched_orders(
        [{5}, {0, 1}, {3}], 0, set()
    )


def test_repeated_orders_are_counted_once():
    # An order is either touched or not, however many runs may have served it.
    assert touched_orders([{2}, {2}, {2}], 1, {2}) == touched_orders([{2}], 0, set())


def test_additional_order_increases_result():
    # Holds for a count (1 -> 2) and a bitmask (2 -> 2+8=10).
    assert touched_orders([{1}, {3}], 0, set()) > touched_orders([{1}], 0, set())


def test_inputs_are_not_modified():
    # A query for touched orders has no reason to alter the history it reads.
    known = [{0, 1}, {2}]
    possible = {3, 4}
    touched_orders(known, 2, possible)
    assert known == [{0, 1}, {2}]
    assert possible == {3, 4}


# LOOKS WRONG: the summary says "Return all orders" but the return type is int, I would expect a set[int] or a stated encoding, because one plain int does not say which orders are meant.

# NOT SETTLED: the meaning of the returned int: is it a bitmask (bit i for order i), a number of orders, or something else?
