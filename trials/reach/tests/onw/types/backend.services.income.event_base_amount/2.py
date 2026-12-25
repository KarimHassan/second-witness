import numpy as np
import pytest

from backend.services.income import event_base_amount

# The documentation names gross, tax, base_currency and base_amount. The keys
# "gross", "tax" and "currency" are taken from those names.
# Conversion cases use a rate of 1.0, or the base currency itself, so the
# expected values do not depend on the direction in which rates are quoted.


def _event(**overrides):
    event = {
        "currency": "USD",
        "gross": 100.0,
        "tax": 15.0,
        "base_currency": "EUR",
        "base_amount": 70.0,
    }
    event.update(overrides)
    return event


@pytest.mark.parametrize("rate", [0.5, 1.0, 2.0])
def test_matching_stamp_returns_stored_amount_at_any_current_rate(rate):
    result = event_base_amount(_event(), rates={"USD": rate, "EUR": 1.0}, base="EUR")
    # stamp EUR == base EUR, so the stored 70.0 is trusted
    assert result == pytest.approx(70.0)


def test_matching_stamp_does_not_recompute_from_native_leg():
    event = _event(gross=500.0, tax=100.0, base_amount=12.34)
    result = event_base_amount(event, rates={"USD": 1.0, "EUR": 1.0}, base="EUR")
    # stored 12.34, not 500 - 100 = 400
    assert result == pytest.approx(12.34)


def test_changed_base_recomputes_net_at_current_rate():
    event = _event(base_currency="GBP", base_amount=999.0)
    result = event_base_amount(event, rates={"USD": 1.0, "EUR": 1.0}, base="EUR")
    # stamp GBP != base EUR: (100 - 15) * 1.0 = 85
    assert result == pytest.approx(85.0)


def test_changed_base_to_native_currency_returns_native_net():
    event = _event(base_currency="EUR", base_amount=70.0)
    result = event_base_amount(event, rates={"USD": 1.0, "EUR": 1.0}, base="USD")
    # stamp EUR != base USD, native is USD: 100 - 15 = 85
    assert result == pytest.approx(85.0)


def test_unstamped_row_recomputes_instead_of_using_stored_amount():
    event = _event(base_amount=999.0)
    del event["base_currency"]
    result = event_base_amount(event, rates={"USD": 1.0, "EUR": 1.0}, base="EUR")
    # no stamp: (100 - 15) * 1.0 = 85
    assert result == pytest.approx(85.0)


def test_legacy_row_without_stamp_or_stored_amount_recomputes():
    event = {"currency": "EUR", "gross": 250.0, "tax": 40.0}
    result = event_base_amount(event, rates={"EUR": 1.0}, base="EUR")
    # 250 - 40 = 210
    assert result == pytest.approx(210.0)


def test_recomputed_amount_is_net_of_zero_tax():
    event = {"currency": "EUR", "gross": 80.0, "tax": 0.0}
    result = event_base_amount(event, rates={"EUR": 1.0}, base="EUR")
    # 80 - 0 = 80
    assert np.isclose(result, 80.0)


# NOT SETTLED: the format and quoting direction of `rates` are not stated; is each value base units per foreign unit or foreign units per base unit, and how are the keys formed?
# NOT SETTLED: the meaning of an omitted `base` is not stated; which currency is the "current base" when `base` is None?
