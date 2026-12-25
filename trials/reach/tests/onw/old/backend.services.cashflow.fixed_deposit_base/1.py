import numpy as np

from backend.services.cashflow import fixed_deposit_base

# The documentation gives neither the transaction schema nor how an account is
# marked `fixed_deposit`, so no expected sum can be derived from it. These tests
# cover only the signature: a float total for an empty transaction list.
# `base` is taken to be a reporting currency code, as the `_base` suffix suggests.


def test_returns_finite_float():
    result = fixed_deposit_base("USD", [])
    assert isinstance(result, float)
    assert np.isfinite(result)


def test_repeated_calls_give_same_total():
    first = fixed_deposit_base("USD", [])
    second = fixed_deposit_base("USD", [])
    # same inputs, same sum: second - first = 0
    assert second == first


def test_does_not_add_to_callers_transaction_list():
    txns = []
    fixed_deposit_base("USD", txns)
    # a sum is a read-only query: 0 entries before, 0 entries after
    assert txns == []


# NOT SETTLED: the transaction fields, signs, opening balances and way of marking an account `fixed_deposit` are not given, so what exact records and arithmetic make up the sum, and where are accounts read from when `txns` is None?
# NOT SETTLED: `base` is not defined, so is it the reporting currency code (and if so, how and at what date are other-currency deposits converted) or something else, such as a data location?
