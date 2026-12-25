# COVERAGE LIMIT: this file is NOT evidence that the leg selection or returned amount is correct.
# The documentation does not name the dict's keys or type values, so no populated transaction
# can be built without guessing. Only the all-legs-absent case is tested.
from backend.core.fx import allocated_leg_amount


def test_transaction_with_no_legs_returns_none():
    # No data at all, so neither the from leg nor the to leg is present -> None
    assert allocated_leg_amount({}) is None


# NOT SETTLED: the input schema is not given; which keys hold the transaction type, the from-leg amount and the to-leg amount, and which type values mean expense and income?
# NOT SETTLED: only expense and income are assigned a leg; what should a transfer or any other transaction type return?
