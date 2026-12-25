import pytest

from backend.core.fx import allocated_leg_amount


def test_transaction_with_no_legs_returns_none():
    # No from leg and no to leg, so the allocated leg is absent for either kind: None
    assert allocated_leg_amount({}) is None


# NOT SETTLED: the dict schema is not given, so amounts, expense/income leg selection, sign handling and a missing selected leg are untested; which keys and values hold the transaction kind, from-leg amount and to-leg amount?
# NOT SETTLED: the leg is documented only for expense and income; what should a transfer or any other transaction kind return?
