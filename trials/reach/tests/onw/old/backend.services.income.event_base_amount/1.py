import numpy as np
import pytest

from backend.services.income import event_base_amount


# Every rate is 1.0, so the expected values do not depend on the quoting direction.
UNIT_RATES = {"USD": 1.0, "EUR": 1.0, "GBP": 1.0}


def make_event(**overrides):
    event = {
        "gross": 1000.0,
        "tax": 150.0,
        "currency": "EUR",
        "base_currency": "USD",
        "base_amount": 935.0,
    }
    event.update(overrides)
    return event


def test_matching_stamp_returns_stored_base_amount():
    result = event_base_amount(make_event(), rates=UNIT_RATES, base="USD")
    # stamp USD == base USD, so the stored 935.0 is trusted (not 1000 - 150 = 850)
    assert result == pytest.approx(935.0)


@pytest.mark.parametrize("rate", [0.25, 1.0, 4.0])
def test_matching_stamp_is_not_revalued_when_rates_move(rate):
    rates = {"USD": 1.0, "EUR": rate}
    result = event_base_amount(make_event(), rates=rates, base="USD")
    # locked historical value: 935.0 whatever today's EUR rate is
    assert result == pytest.approx(935.0)


def test_matching_stamp_trusts_base_amount_for_random_values():
    rng = np.random.default_rng(0)
    for stored in rng.uniform(1.0, 1e6, size=20):
        event = make_event(base_amount=float(stored))
        result = event_base_amount(event, rates=UNIT_RATES, base="USD")
        # expected is exactly the stored write-time amount
        assert result == pytest.approx(float(stored))


def test_changed_base_recomputes_net_in_native_currency_equal_to_new_base():
    result = event_base_amount(make_event(), rates=UNIT_RATES, base="EUR")
    # stamp USD != base EUR; native is EUR, so 1000 - 150 = 850, not the stored 935
    assert result == pytest.approx(850.0)


def test_changed_base_recomputes_foreign_leg_with_unit_rates():
    result = event_base_amount(make_event(), rates=UNIT_RATES, base="GBP")
    # stamp USD != base GBP; (1000 - 150) * 1.0 = 850
    assert result == pytest.approx(850.0)


def test_unstamped_row_without_base_currency_is_recomputed():
    event = make_event()
    del event["base_currency"]
    result = event_base_amount(event, rates=UNIT_RATES, base="USD")
    # unstamped: (1000 - 150) * 1.0 = 850, stored 935 is not trusted
    assert result == pytest.approx(850.0)


def test_legacy_row_without_stamp_or_base_amount_is_recomputed():
    event = make_event()
    del event["base_currency"]
    del event["base_amount"]
    result = event_base_amount(event, rates=UNIT_RATES, base="USD")
    # (1000 - 150) * 1.0 = 850
    assert result == pytest.approx(850.0)


@pytest.mark.parametrize(
    "gross, tax, expected",
    [
        (500.0, 0.0, 500.0),        # 500 - 0 = 500
        (200.0, 30.0, 170.0),       # 200 - 30 = 170
        (1234.56, 185.18, 1049.38), # 1234.56 - 185.18 = 1049.38
    ],
)
def test_recompute_is_gross_minus_tax(gross, tax, expected):
    event = make_event(gross=gross, tax=tax)
    result = event_base_amount(event, rates=UNIT_RATES, base="EUR")
    assert result == pytest.approx(expected)


# NOT SETTLED: the format of `rates` and its quoting direction are not stated; is each value units of that currency per one base unit, per one reference currency, or base units per one unit of that currency?
# NOT SETTLED: the event keys for the native currency, gross and tax are not named (these tests take them to be "currency", "gross" and "tax"); what are the exact keys?
