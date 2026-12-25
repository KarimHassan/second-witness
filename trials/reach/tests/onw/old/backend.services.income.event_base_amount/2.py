import numpy as np
import pytest

from backend.services.income import event_base_amount

# Recompute tests use a native currency equal to the current base, so the
# conversion is the identity whatever the direction of the rate quote.


@pytest.mark.parametrize(
    "stored, gross, tax",
    [
        (87.25, 100.0, 15.0),
        (0.5, 1000.0, 0.0),
        (-42.5, -50.0, -7.5),
        (123456.78, 10.0, 1.0),
    ],
)
def test_matching_stamp_trusts_stored_base_amount(stored, gross, tax):
    event = {
        "currency": "EUR",
        "gross": gross,
        "tax": tax,
        "base_currency": "USD",
        "base_amount": stored,
    }
    # Stamp USD == base USD, so the result is the stored amount itself.
    result = event_base_amount(event, rates={"USD": 1.0, "EUR": 2.0}, base="USD")
    assert np.isclose(result, stored, rtol=0, atol=1e-9)


def test_matching_stamp_is_not_revalued_when_rates_change():
    event = {
        "currency": "EUR",
        "gross": 100.0,
        "tax": 10.0,
        "base_currency": "USD",
        "base_amount": 99.0,
    }
    first = event_base_amount(event, rates={"USD": 1.0, "EUR": 0.5}, base="USD")
    second = event_base_amount(event, rates={"USD": 1.0, "EUR": 4.0}, base="USD")
    # Historical-rate lock: both equal the stored 99.0.
    assert first == pytest.approx(99.0)
    assert second == pytest.approx(99.0)


def test_stamp_mismatch_recomputes_from_native_gross_less_tax():
    event = {
        "currency": "USD",
        "gross": 200.0,
        "tax": 30.0,
        "base_currency": "EUR",
        "base_amount": 999.0,
    }
    result = event_base_amount(event, rates={"USD": 1.0}, base="USD")
    # (200.0 - 30.0) * 1 = 170.0; the stored EUR-based 999.0 is stale.
    assert result == pytest.approx(170.0)


def test_unstamped_legacy_row_recomputes():
    event = {
        "currency": "USD",
        "gross": 80.0,
        "tax": 12.5,
        "base_amount": 555.0,
    }
    result = event_base_amount(event, rates={"USD": 1.0}, base="USD")
    # (80.0 - 12.5) * 1 = 67.5; without a stamp, 555.0 is not trusted.
    assert result == pytest.approx(67.5)


def test_unstamped_row_without_stored_amount_recomputes():
    event = {"currency": "USD", "gross": 50.0, "tax": 5.0}
    result = event_base_amount(event, rates={"USD": 1.0}, base="USD")
    # (50.0 - 5.0) * 1 = 45.0
    assert result == pytest.approx(45.0)


def test_recomputed_net_can_be_negative():
    event = {"currency": "USD", "gross": -40.0, "tax": -6.0}
    result = event_base_amount(event, rates={"USD": 1.0}, base="USD")
    # -40.0 - (-6.0) = -34.0
    assert result == pytest.approx(-34.0)


# NOT SETTLED: the layout and quote direction of `rates` are not given, so cross-currency conversion is untested; is each value base units per foreign unit or foreign units per base unit, and how is it keyed?
# NOT SETTLED: the event key holding the native currency is not named (these tests assume "currency"); what is the documented event schema?
