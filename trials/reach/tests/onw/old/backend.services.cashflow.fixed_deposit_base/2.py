import numpy as np

from backend.services.cashflow import fixed_deposit_base

# Coverage limit: these tests do NOT verify the summed value. The documentation
# does not say how an account is marked `fixed_deposit`, how its balance is
# derived from `txns`, or how `base` affects the amount. A passing run is
# therefore not evidence that the sum is correct.


def test_returns_float_for_explicit_empty_transaction_list():
    result = fixed_deposit_base("USD", txns=[])

    # Signature: -> float. No value is asserted, because account balances
    # may come from somewhere other than `txns`.
    assert isinstance(result, float)


def test_result_is_finite_for_explicit_empty_transaction_list():
    result = fixed_deposit_base("USD", txns=[])

    # A sum of account balances is an amount of money, so not NaN or infinity.
    assert np.isfinite(result)


# NOT SETTLED: the `txns` keys and the source of accounts, types and opening balances are not given; which fields determine each `fixed_deposit` account's balance?
# NOT SETTLED: `base` is not defined; is it the reporting currency code, and if so, at what rate and date are deposits in other currencies converted?
