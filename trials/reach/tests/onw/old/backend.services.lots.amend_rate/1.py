import inspect

import pytest

from backend.services.lots import amend_rate


# These tests do NOT verify the rate that amend_rate returns. The documentation
# gives neither the dictionary keys nor the acquire rule needed to do so.

def test_signature_matches_documentation():
    # Documented parameters, in order: lot, change, cost_ccy, base.
    parameters = list(inspect.signature(amend_rate).parameters)
    assert parameters == ["lot", "change", "cost_ccy", "base"]


def test_same_currency_new_cost_keeps_trusted_stamp():
    pytest.skip(
        "Not verified: the keys for the lot's currency and trusted stamp, "
        "and for the new cost and currency in the change, are not documented."
    )


def test_other_changes_use_acquire_authority():
    pytest.skip(
        "Not verified: the acquire rule for choosing a rate is not documented."
    )


# NOT SETTLED: the structure of `lot` and `change` is not given; which keys hold the existing cost currency, the trusted rate stamp, the new cost and the new currency, and what makes a stamp "trusted"?
# NOT SETTLED: "the same authority as an acquire" is undefined; which rate sources does an acquire use, in what priority and quote direction (base per cost_ccy or the reverse), and when does it return None?
