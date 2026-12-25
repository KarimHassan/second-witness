import inspect

from backend.services.lots import amend_rate

# These tests do NOT show that the rate calculation is correct. They check only the
# published signature. The documentation names neither the keys of `lot` and `change`
# nor the acquire rule, so no expected rate can be derived from it.


def test_amend_rate_is_callable():
    assert callable(amend_rate)


def test_amend_rate_has_documented_parameters_in_order():
    # Taken directly from the signature: lot, change, cost_ccy, base
    names = list(inspect.signature(amend_rate).parameters)
    assert names == ["lot", "change", "cost_ccy", "base"]


# NOT SETTLED: the keys of `lot` and `change` (cost, currency, date, trusted rate stamp) are not given; which keys hold them, and is `cost_ccy` the lot's old currency or the corrected one?
# NOT SETTLED: "the same authority as an acquire" and "trusted stamp" are undefined; which rate sources apply in what order and direction (base per cost currency or the reverse), what makes a stamp trusted, and when is the result None?
