import pytest

from akkudoktoreos.devices.appliancehistory import touched_orders


def run(known):
    # Only recorded runs: no unknown runs and no extra possible orders.
    return touched_orders(known, 0, set())


def test_no_past_run_touches_nothing():
    # No runs, so no orders: a count of 0, or an empty bit set = 0.
    assert run([]) == 0


def test_single_run_with_order_zero():
    # Orders {0}: count = 1, and bit set 2**0 = 1.
    assert run([{0}]) == 1


def test_repeated_order_zero_is_not_counted_twice():
    # Union {0} | {0} = {0}: count = 1, and bit set 2**0 = 1.
    assert run([{0}, {0}]) == 1


def test_returns_int():
    assert isinstance(run([{0, 2}]), int)


@pytest.mark.parametrize(
    "first, second",
    [
        # Run order is irrelevant to the union {1, 2, 4}.
        ([{1}, {2, 4}], [{2, 4}, {1}]),
        # Separate or combined candidates both give the union {1, 3}.
        ([{1}, {3}], [{1, 3}]),
        # A repeated run adds no order: union stays {2, 5}.
        ([{2, 5}], [{2, 5}, {2, 5}]),
        # Overlapping runs: {0, 1} | {1, 2} = {0, 1, 2}.
        ([{0, 1}, {1, 2}], [{0, 1, 2}]),
        # A run with no candidate order adds nothing to {3}.
        ([{3}], [{3}, set()]),
    ],
)
def test_same_union_gives_same_result(first, second):
    assert run(first) == run(second)


def test_additional_order_increases_result():
    # {0} -> 1; {0, 1} -> count 2 or bit set 1 + 2 = 3, both greater than 1.
    assert run([{0}, {1}]) > run([{0}])


def test_inputs_are_not_modified():
    known = [{0, 1}, {2}]
    run(known)
    assert known == [{0, 1}, {2}]


# LOOKS WRONG: the docstring says "Return all orders" but the return type is `int`, I would expect a set of orders or a stated integer encoding, because a plain int does not by itself name several orders.
# NOT SETTLED: the meaning of the returned int; is it a bit mask with bit i for order i, a number of orders, or something else?
# NOT SETTLED: the roles of `unknown` and `possible`; is `unknown` a number of unrecorded runs, each able to serve any order in `possible`, or something else such as a bit mask?
