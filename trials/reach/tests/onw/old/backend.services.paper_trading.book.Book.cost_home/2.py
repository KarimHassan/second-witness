import pytest

from backend.services.paper_trading.book import Book

# LIMITED COVERAGE: these tests do not show that cost_home is correct.
# The documentation does not give the keys of a lot dict, so no lot can be built
# without guessing. Stamped rates, the current_rate fallback, fees, mixed lots
# and the None result are all UNTESTED.


@pytest.mark.parametrize("current_rate", [None, 1.0, 1.5])
def test_unknown_asset_has_zero_home_cost(current_rate):
    book = Book()
    result = book.cost_home("NOT_HELD", current_rate)
    # No lot exists, so no lot "can be valued neither way": the result is not None.
    assert result is not None
    # Remaining cost of no lots = 0
    assert result == pytest.approx(0.0)


@pytest.mark.parametrize("current_rate", [None, 1.0, 1.5])
def test_asset_with_no_remaining_lots_has_zero_home_cost(current_rate):
    book = Book(lots={"ASSET": []})
    result = book.cost_home("ASSET", current_rate)
    assert result is not None
    # Sum over zero remaining lots = 0
    assert result == pytest.approx(0.0)


# NOT SETTLED: the keys of a lot dict are not documented; which keys hold the quantity, cost, fees, currency and stamped rate?
# NOT SETTLED: an unstamped lot already in the home currency with current_rate=None could be valued at 1.0 or give None; which is intended?
