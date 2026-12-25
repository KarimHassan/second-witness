from datetime import datetime, timezone

import pytest

from freqtrade.persistence.trade_model import LocalTrade


def make_trade(max_rate=None, min_rate=None, is_short=False):
    trade = LocalTrade(
        pair="ETH/USDT",
        exchange="binance",
        open_rate=100.0,
        amount=1.0,
        stake_amount=100.0,
        fee_open=0.001,
        fee_close=0.001,
        open_date=datetime(2024, 1, 1, tzinfo=timezone.utc),
        is_short=is_short,
    )
    trade.max_rate = max_rate
    trade.min_rate = min_rate
    return trade


def test_first_observation_sets_both_extremes():
    trade = make_trade()
    trade.adjust_min_max_rates(110.0, 90.0)
    # max of observed high 110 (also above open 100) = 110
    assert trade.max_rate == pytest.approx(110.0)
    # min of observed low 90 (also below open 100) = 90
    assert trade.min_rate == pytest.approx(90.0)


def test_new_high_and_new_low_update_both():
    trade = make_trade(max_rate=110.0, min_rate=90.0)
    trade.adjust_min_max_rates(120.0, 80.0)
    # max(110, 120) = 120
    assert trade.max_rate == pytest.approx(120.0)
    # min(90, 80) = 80
    assert trade.min_rate == pytest.approx(80.0)


def test_prices_inside_range_leave_extremes_unchanged():
    trade = make_trade(max_rate=120.0, min_rate=80.0)
    trade.adjust_min_max_rates(105.0, 95.0)
    # max(120, 105) = 120
    assert trade.max_rate == pytest.approx(120.0)
    # min(80, 95) = 80
    assert trade.min_rate == pytest.approx(80.0)


def test_only_maximum_moves():
    trade = make_trade(max_rate=110.0, min_rate=90.0)
    trade.adjust_min_max_rates(130.0, 95.0)
    # max(110, 130) = 130
    assert trade.max_rate == pytest.approx(130.0)
    # min(90, 95) = 90
    assert trade.min_rate == pytest.approx(90.0)


def test_only_minimum_moves():
    trade = make_trade(max_rate=110.0, min_rate=90.0)
    trade.adjust_min_max_rates(105.0, 70.0)
    # max(110, 105) = 110
    assert trade.max_rate == pytest.approx(110.0)
    # min(90, 70) = 70
    assert trade.min_rate == pytest.approx(70.0)


@pytest.mark.parametrize("is_short", [False, True])
def test_sequence_tracks_running_extremes(is_short):
    trade = make_trade(is_short=is_short)
    for high, low in [(104.0, 97.0), (115.0, 101.0), (103.0, 85.0), (108.0, 92.0)]:
        trade.adjust_min_max_rates(high, low)
    # max(104, 115, 103, 108) = 115
    assert trade.max_rate == pytest.approx(115.0)
    # min(97, 101, 85, 92) = 85
    assert trade.min_rate == pytest.approx(85.0)


def test_same_price_for_high_and_low():
    trade = make_trade(max_rate=110.0, min_rate=90.0)
    trade.adjust_min_max_rates(125.0, 125.0)
    # max(110, 125) = 125
    assert trade.max_rate == pytest.approx(125.0)
    # min(90, 125) = 90
    assert trade.min_rate == pytest.approx(90.0)


# NOT SETTLED: when max_rate or min_rate is unset and the first prices lie entirely on one side of open_rate, should open_rate count as an observed extreme?
