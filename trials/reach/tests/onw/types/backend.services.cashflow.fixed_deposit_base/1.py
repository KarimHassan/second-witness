import math

import numpy as np

from backend.services.cashflow import fixed_deposit_base

# The documentation gives no transaction schema and no way to define accounts or
# their types, so no expected sum can be derived from it. These tests check only
# the documented return type. They do not verify the summation itself.


def test_returns_finite_float_for_empty_transaction_list():
    result = fixed_deposit_base("USD", txns=[])

    # Signature: -> float. The value is not asserted, because account balances
    # may come from somewhere other than txns.
    assert isinstance(result, (float, np.floating))
    assert math.isfinite(result)


# NOT SETTLED: the keys of each `txns` dict and the source of accounts, types and opening balances are not given; what inputs determine a `fixed_deposit` account's balance, and what does `txns=None` load?
# NOT SETTLED: `base` and "_base" suggest conversion to a base currency, but no rate source or rate date is stated; how are deposits held in other currencies converted?
