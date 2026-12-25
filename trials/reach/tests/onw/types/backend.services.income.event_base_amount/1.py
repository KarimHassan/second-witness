import numpy as np
import pytest

from backend.services.income import event_base_amount


def _event(**overrides):
    event = {
        "currency": "USD",
        "gross": 1000.0,
        "tax": 150.0,
        "base_currency": "EUR",
        "base_amount": 777.25,
    }
    event.update(overrides)
    return event


def test_matching_stamp_returns_stored_base_amount():
    # Stamp EUR == current base EUR, so the stored 777.25 is trusted
    result = event_base_amount(_event(), rates={}, base="EUR")
    assert result == pytest.approx(777.25)


def test_matching_stamp_does_not_need_rates():
    # The locked value needs no current FX: expected 777.25
    result = event_base_amount(_event(), rates=None, base="EUR")
    assert result == pytest.approx(777.25)


@pytest.mark.parametrize("stored", [1.5, 850.0, 12345.67])
def test_matching_stamp_trusts_stored_value_over_native_leg(stored):
    # Expected value is the stored amount, not one derived from 1000 - 150
    result = event_base_amount(_event(base_amount=stored), rates={}, base="EUR")
    assert result == pytest.approx(stored)


def test_matching_stamp_with_native_equal_to_base_still_trusts_stored_value():
    # Stamp matches, so 777.25 is returned rather than 1000 - 150 = 850
    result = event_base_amount(_event(currency="EUR"), rates={}, base="EUR")
    assert result == pytest.approx(777.25)


def test_changed_base_recomputes_net_from_native_leg():
    # Stamp EUR != current base USD; native is USD, so no conversion: 1000 - 150 = 850
    result = event_base_amount(_event(), rates={}, base="USD")
    assert result == pytest.approx(850.0)


def test_unstamped_legacy_row_recomputes():
    # No stamp, so stored 777.25 is not trusted; USD to USD: 1000 - 150 = 850
    event = _event()
    del event["base_currency"]
    result = event_base_amount(event, rates={}, base="USD")
    assert result == pytest.approx(850.0)


def test_none_stamp_is_treated_as_unstamped():
    # Stamp is None, so recompute: 1000 - 150 = 850
    result = event_base_amount(_event(base_currency=None), rates={}, base="USD")
    assert result == pytest.approx(850.0)


@pytest.mark.parametrize(
    "gross, tax, expected",
    [
        (500.0, 0.0, 500.0),       # 500 - 0 = 500
        (200.0, 30.0, 170.0),      # 200 - 30 = 170
        (99.99, 14.99, 85.0),      # 99.99 - 14.99 = 85.00
        (1e9, 2.5e8, 7.5e8),       # 1,000,000,000 - 250,000,000 = 750,000,000
    ],
)
def test_recomputed_amount_is_gross_minus_tax(gross, tax, expected):
    event = _event(gross=gross, tax=tax, base_currency="GBP")
    result = event_base_amount(event, rates={}, base="USD")
    assert np.isclose(result, expected)


# NOT SETTLED: the structure and quote direction of `rates` (and the event key for the native currency, assumed here to be "currency") are not given; are rates foreign units per base unit or base units per foreign unit, and how are they keyed?
# NOT SETTLED: the meaning of `base=None` is not stated; which currency is then treated as the current base?
