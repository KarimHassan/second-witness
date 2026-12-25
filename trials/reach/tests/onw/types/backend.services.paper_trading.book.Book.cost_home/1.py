import pytest

from backend.services.paper_trading.book import Book

# COVERAGE WARNING: these tests do NOT verify the main calculation of cost_home.
# The documentation and class outline do not give the keys of a lot dict, and no
# public method that creates a lot is listed. Any lot built here would rest on
# guessed key names. The untested behaviour is reported as skipped below, so a
# passing run is not read as evidence that it is correct.

NO_LOT_SCHEMA = "UNVERIFIED: the lot dict keys are not documented"


@pytest.mark.parametrize("current_rate", [None, 1.25])
def test_unknown_asset_has_zero_home_cost(current_rate):
    book = Book()
    # no lots, so nothing remains and no lot is unvaluable: cost = 0
    assert book.cost_home("ABSENT", current_rate) == pytest.approx(0.0)


@pytest.mark.parametrize("current_rate", [None, 1.25])
def test_asset_with_no_remaining_lots_has_zero_home_cost(current_rate):
    book = Book(lots={"ABC": []})
    # sum over zero remaining lots = 0
    assert book.cost_home("ABC", current_rate) == pytest.approx(0.0)


def test_cost_home_does_not_add_a_holding_for_unknown_asset():
    book = Book()
    book.cost_home("ABSENT", 1.25)
    # a cost query buys nothing, so there are still no held keys
    assert list(book.held_keys()) == []


@pytest.mark.skip(reason=NO_LOT_SCHEMA)
def test_each_lot_uses_its_own_stamped_rate():
    pass


@pytest.mark.skip(reason=NO_LOT_SCHEMA)
def test_unstamped_lot_uses_current_rate():
    pass


@pytest.mark.skip(reason=NO_LOT_SCHEMA)
def test_unstamped_lot_without_current_rate_returns_none():
    pass


@pytest.mark.skip(reason=NO_LOT_SCHEMA)
def test_home_cost_includes_fees():
    pass


# NOT SETTLED: the keys of a lot dict (quantity, price or cost, fees, stamped rate) are not given; which keys and units does a lot use?
# NOT SETTLED: the direction of the exchange rate is not stated; is it home units per cost-currency unit (multiply) or the inverse (divide)?
