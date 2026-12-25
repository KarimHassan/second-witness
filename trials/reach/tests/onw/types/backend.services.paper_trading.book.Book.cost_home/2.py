import pytest

from backend.services.paper_trading.book import Book

# Coverage is very limited. The outline gives lots only as list[dict], with no
# key names for quantity, price, fees or stamped rate, and no method that adds a
# lot. The main rules (stamped rate per lot, fallback to current_rate, None for
# an unvaluable lot) are therefore NOT tested here. Passing these tests is not
# evidence that those rules are correct.


@pytest.mark.parametrize("current_rate", [1.25, None])
def test_asset_never_held_has_zero_home_cost(current_rate):
    book = Book()
    # No lots: the remaining cost is an empty sum = 0. No lot fails to be
    # valued, so the documented None case does not arise.
    assert book.cost_home("ABSENT", current_rate) == pytest.approx(0.0)


@pytest.mark.parametrize("current_rate", [1.25, None])
def test_asset_with_empty_lot_list_has_zero_home_cost(current_rate):
    book = Book(lots={"SOLD_OUT": []})
    # No remaining lots: empty sum = 0
    assert book.cost_home("SOLD_OUT", current_rate) == pytest.approx(0.0)


# NOT SETTLED: the lot dictionary schema is not given, so which keys hold quantity, price or cost, fees and the stamped rate?
# NOT SETTLED: for a home-currency lot with no stamp and current_rate=None, is the rate taken as 1 or is the result None?
