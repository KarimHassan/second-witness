import pytest

from backend.core.fx import allocated_leg_amount

# The documentation does not name the dict keys for the transaction type or for
# either leg's amount. Only cases that hold under any key naming are tested.
# These tests do NOT check which leg is picked or the magnitude returned.


def test_empty_transaction_has_no_leg_so_returns_none():
    # no from leg and no to leg -> the allocated leg is absent -> None
    assert allocated_leg_amount({}) is None


def test_empty_transaction_is_not_modified():
    t = {}
    allocated_leg_amount(t)
    # a lookup of a leg amount should leave the input as it was: {} -> {}
    assert t == {}


# NOT SETTLED: the input schema is not given, so leg selection, magnitude and the absent-leg case on a real transaction are untested; which keys and values hold the transaction type, the from amount and the to amount?
# NOT SETTLED: only expense and income are described; what should a transfer or any other transaction type return?
