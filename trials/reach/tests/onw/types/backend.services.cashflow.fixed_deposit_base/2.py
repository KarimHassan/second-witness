import numpy as np
import pytest

from backend.services.cashflow import fixed_deposit_base


# The documentation gives no transaction or account schema, so no balance can be
# built here without guessing. These tests cover only the declared return type.
# They do not show that the fixed-deposit sum is correct.

@pytest.mark.parametrize("base", ["USD", "EUR"])
def test_returns_float_for_empty_transaction_list(base):
    result = fixed_deposit_base(base, txns=[])
    assert isinstance(result, float)  # signature: -> float


@pytest.mark.parametrize("base", ["USD", "EUR"])
def test_returns_finite_amount_for_empty_transaction_list(base):
    result = fixed_deposit_base(base, txns=[])
    assert np.isfinite(result)  # a sum of locked cash is an amount, not NaN or inf


# NOT SETTLED: the keys of `txns` and how they define a `fixed_deposit` account and its balance are not given (nor where accounts come from when `txns` is None or empty); what is the input schema and balance rule?
# NOT SETTLED: `base` is presumably the reporting currency, but the source and date of exchange rates for deposits in other currencies are not stated; which rate should convert them?
