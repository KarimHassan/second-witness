# These tests check only the interface. They are NOT evidence that the rate returned is correct.
# The documentation names neither the keys of `lot` and `change` nor the rule an acquire follows,
# so no input with a known expected rate can be built without guessing.
import inspect

import pytest

from backend.services.lots import amend_rate


def test_amend_rate_has_documented_parameters_in_order():
    # documented: (lot, change, cost_ccy, base)
    params = list(inspect.signature(amend_rate).parameters)
    assert params == ["lot", "change", "cost_ccy", "base"]


@pytest.mark.skip(reason="Not verified: the keys for cost, currency and trusted stamp are undocumented")
def test_same_currency_cost_correction_keeps_trusted_stamp():
    # documented: new cost in the SAME currency -> result equals the lot's existing stamp
    pass


@pytest.mark.skip(reason="Not verified: the acquire rate authority is undocumented")
def test_other_corrections_follow_acquire_authority():
    # documented: every other case -> same rate an acquire would stamp
    pass


# NOT SETTLED: the dictionary layout is not given; which keys in `lot` and `change` hold the cost, its currency and the trusted rate stamp, and what makes a stamp trusted?
# NOT SETTLED: "the same authority as an acquire" is not defined; which source supplies that rate, in which direction (base per cost_ccy or the reverse), and when is it None?
