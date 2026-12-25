# SCOPE: these tests do NOT verify the conversion of lots into the home currency.
# The documentation does not give the keys of a lot dict (quantity, cost, stamped rate),
# and no listed public method creates a lot. Per-lot rates, the current_rate fallback,
# fee inclusion and the None result are therefore untested.
# A pass here is not evidence that cost_home is correct for any real holding.

import pytest

from backend.services.paper_trading.book import Book


@pytest.mark.parametrize("current_rate", [None, 1.0, 1.25])
def test_asset_never_held_has_no_cost(current_rate):
    book = Book()
    # no lots, so the sum of lot costs is 0; no lot exists that could force None
    assert book.cost_home("ABSENT", current_rate) == pytest.approx(0.0)


@pytest.mark.parametrize("current_rate", [None, 1.25])
def test_asset_with_empty_lot_list_has_no_cost(current_rate):
    book = Book(lots={"X": []})
    # sum over zero lots = 0
    assert book.cost_home("X", current_rate) == pytest.approx(0.0)


def test_cash_is_not_part_of_holding_cost():
    book = Book(cash={"USD": 500.0})
    # cash is not a lot of asset "X": remaining lot cost = 0
    assert book.cost_home("X", 2.0) == pytest.approx(0.0)


def test_query_does_not_add_a_holding():
    book = Book()
    book.cost_home("X", None)
    # a cost query is a read, so the book still has no entry for "X"
    assert "X" not in book.lots


# NOT SETTLED: the lot dict layout is not documented; which keys hold a lot's quantity, cost (and fees) and stamped rate?
# NOT SETTLED: the direction of the stamped rate and current_rate is not stated; are they home units per cost-currency unit (multiply) or the inverse (divide)?
