import pytest
from datetime import datetime, timezone

from freqtrade.persistence.trade_model import LocalTrade


@pytest.fixture(autouse=True)
def clean_state():
    previous = LocalTrade.use_db
    LocalTrade.use_db = False
    LocalTrade.reset_trades()
    yield
    LocalTrade.reset_trades()
    LocalTrade.use_db = previous


def make_trade(pair="ETH/BTC", is_open=True, trade_id=1):
    base, quote = pair.split("/")
    return LocalTrade(
        id=trade_id,
        pair=pair,
        base_currency=base,
        stake_currency=quote,
        exchange="binance",
        is_open=is_open,
        open_rate=100.0,
        amount=2.0,
        stake_amount=200.0,
        fee_open=0.001,
        fee_close=0.001,
        leverage=1.0,
        open_date=datetime(2024, 1, 1, tzinfo=timezone.utc),
    )


def identities(trades):
    # Order is not documented, so compare the sorted object identities
    return sorted(id(t) for t in trades)


def close_trade(trade):
    trade.close_date = datetime(2024, 1, 2, tzinfo=timezone.utc)
    trade.close(110.0, show_msg=False)
    LocalTrade.close_bt_trade(trade)


def test_no_trades_gives_empty_list():
    result = LocalTrade.get_open_trades()
    # no trades added -> 0 open trades
    assert list(result) == []


def test_single_open_trade_is_returned():
    trade = make_trade()
    LocalTrade.add_bt_trade(trade)
    result = LocalTrade.get_open_trades()
    # 1 open trade added -> length 1
    assert len(result) == 1
    assert result[0] is trade


def test_all_open_trades_across_pairs_are_returned():
    trades = [
        make_trade("ETH/BTC", trade_id=1),
        make_trade("LTC/BTC", trade_id=2),
        make_trade("XRP/BTC", trade_id=3),
    ]
    for trade in trades:
        LocalTrade.add_bt_trade(trade)
    result = LocalTrade.get_open_trades()
    # 3 open trades added -> exactly those 3, each once
    assert identities(result) == identities(trades)


def test_multiple_open_trades_on_same_pair_are_returned():
    first = make_trade(trade_id=1)
    second = make_trade(trade_id=2)
    LocalTrade.add_bt_trade(first)
    LocalTrade.add_bt_trade(second)
    result = LocalTrade.get_open_trades()
    # 2 open trades on one pair -> both
    assert identities(result) == identities([first, second])


def test_trade_added_as_closed_is_excluded():
    open_trade = make_trade(trade_id=1)
    closed_trade = make_trade("LTC/BTC", is_open=False, trade_id=2)
    closed_trade.close_profit_abs = 0.0
    closed_trade.close_profit = 0.0
    LocalTrade.add_bt_trade(open_trade)
    LocalTrade.add_bt_trade(closed_trade)
    result = LocalTrade.get_open_trades()
    # 2 added - 1 closed = 1 open
    assert identities(result) == identities([open_trade])


def test_trade_closed_later_is_excluded():
    first = make_trade("ETH/BTC", trade_id=1)
    second = make_trade("LTC/BTC", trade_id=2)
    LocalTrade.add_bt_trade(first)
    LocalTrade.add_bt_trade(second)
    close_trade(first)
    result = LocalTrade.get_open_trades()
    # 2 open - 1 closed = 1 open
    assert identities(result) == identities([second])


def test_all_trades_closed_gives_empty_list():
    trade = make_trade()
    LocalTrade.add_bt_trade(trade)
    close_trade(trade)
    result = LocalTrade.get_open_trades()
    # 1 open - 1 closed = 0 open
    assert list(result) == []


def test_removed_trade_is_excluded():
    first = make_trade("ETH/BTC", trade_id=1)
    second = make_trade("LTC/BTC", trade_id=2)
    LocalTrade.add_bt_trade(first)
    LocalTrade.add_bt_trade(second)
    LocalTrade.remove_bt_trade(first)
    result = LocalTrade.get_open_trades()
    # 2 open - 1 removed = 1 open
    assert identities(result) == identities([second])


def test_reset_clears_open_trades():
    LocalTrade.add_bt_trade(make_trade())
    LocalTrade.reset_trades()
    result = LocalTrade.get_open_trades()
    # reset removes all backtesting trades -> 0 open
    assert list(result) == []


def test_repeated_retrieval_does_not_change_result():
    trade = make_trade()
    LocalTrade.add_bt_trade(trade)
    first_result = identities(LocalTrade.get_open_trades())
    second_result = identities(LocalTrade.get_open_trades())
    # retrieving is a read: 1 open trade both times
    assert first_result == identities([trade])
    assert second_result == identities([trade])

# NOT SETTLED: "Retrieve open trades" does not say whether the result is a snapshot or a live internal list; should later opening or closing of trades, or edits to the returned list, affect it?
