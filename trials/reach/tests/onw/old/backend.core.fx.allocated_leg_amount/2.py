import pytest

from backend.core.fx import allocated_leg_amount

# Coverage is deliberately minimal. The documentation does not name the dict's keys
# (for transaction type, from leg or to leg), so the expense/income leg selection
# and the returned magnitude are NOT verified by this file.


def test_transaction_with_no_legs_returns_none():
    # Neither the from leg nor the to leg is present, so the selected leg is absent -> None
    assert allocated_leg_amount({}) is None


# NOT SETTLED: the input schema is not given; which keys and values identify expense vs income, and which keys hold the from-leg and to-leg native amounts?
# NOT SETTLED: "native magnitude" does not say how legs are stored; can a leg amount be negative, and if so must the result be its absolute value?
