import inspect

from backend.services.lots import amend_rate

# These tests check only the documented interface, NOT the rate that is returned.
# They are not evidence that amend_rate is correct: a behavioural test would need
# dictionary keys and acquire rules that the documentation does not give.


def test_amend_rate_is_callable():
    assert callable(amend_rate)


def test_amend_rate_has_documented_parameters():
    # Expected names and order are copied from the documented signature.
    names = list(inspect.signature(amend_rate).parameters)
    assert names == ["lot", "change", "cost_ccy", "base"]


# NOT SETTLED: the keys of `lot` and `change` (stored stamp, corrected cost, currency, any stated rate) are not given, so keeping the stamp is untested; what are they, and is `cost_ccy` the lot's old or corrected currency?
# NOT SETTLED: "the same authority as an acquire" is not defined; which sources supply the rate, in what order of precedence, in which direction (base per cost currency or the reverse), and when is the result None?
