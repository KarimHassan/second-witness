import pytest

from akkudoktoreos.devices.appliancehistory import touched_orders


def test_no_runs_touch_nothing():
    # No known runs, no unknown runs, no possible orders: nothing served = 0
    assert touched_orders([], 0, set()) == 0


def test_single_run_serving_order_zero():
    # Only order 0: count of {0} = 1, and bit mask of {0} = 2**0 = 1
    assert touched_orders([{0}], 0, set()) == 1


def test_repeated_order_zero_is_counted_once():
    # Union {0} | {0} = {0}: count = 1, bit mask = 2**0 = 1
    assert touched_orders([{0}, {0}], 0, set()) == 1


def test_result_is_an_int():
    # The signature states an int result
    assert isinstance(touched_orders([{1}, {2}], 0, set()), int)


def test_a_served_order_gives_a_nonzero_result():
    # Order 1 was served, so the result differs from "nothing" (0) and is positive
    assert touched_orders([{1}], 0, set()) > 0


def test_order_of_past_runs_does_not_matter():
    # {1} | {3} = {3} | {1} = {1, 3}
    assert touched_orders([{1}, {3}], 0, set()) == touched_orders([{3}, {1}], 0, set())


def test_duplicate_run_adds_no_new_order():
    # {2} | {2} = {2}
    assert touched_orders([{2}, {2}], 0, set()) == touched_orders([{2}], 0, set())


def test_every_candidate_of_an_ambiguous_run_is_touched():
    # A run that may have served 1 or 2 touches {1, 2}, as do runs {1} and {2}
    assert touched_orders([{1, 2}], 0, set()) == touched_orders([{1}, {2}], 0, set())


@pytest.mark.parametrize(
    "smaller, larger",
    [
        ([{1}], [{1}, {2}]),  # {1} is a proper subset of {1, 2}
        ([{1}], [{1, 2}]),  # {1} is a proper subset of {1, 2}
        ([{0}, {1}], [{0}, {1}, {4}]),  # {0, 1} is a proper subset of {0, 1, 4}
    ],
)
def test_more_touched_orders_give_a_larger_result(smaller, larger):
    # An int standing for "all orders" must grow when an order is added
    assert touched_orders(larger, 0, set()) > touched_orders(smaller, 0, set())


# LOOKS WRONG: "Return all orders" with return type int, I would expect a set[int], or documentation saying how an int encodes the orders (count, bit mask or other), because a single int does not by itself list orders.

# NOT SETTLED: The meaning of `unknown` and `possible` is not stated; is `unknown` the number of past runs with no identified order, each able to have served any order in `possible`, and is `possible` ignored when `unknown` is 0?
# NOT SETTLED: The int result has no stated encoding; is it the number of touched orders, a bit mask with bit i for order i, or something else?
