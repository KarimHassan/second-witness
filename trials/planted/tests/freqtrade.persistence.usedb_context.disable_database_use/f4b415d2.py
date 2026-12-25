import pytest
from datetime import datetime, timezone

from freqtrade.persistence import PairLocks, Trade
from freqtrade.persistence.usedb_context import disable_database_use


@pytest.fixture(autouse=True)
def isolate_model_state(monkeypatch):
    # Start with database usage enabled; monkeypatch restores global state afterwards.
    monkeypatch.setattr(PairLocks, "use_db", True)
    monkeypatch.setattr(Trade, "use_db", True)
    monkeypatch.setattr(PairLocks, "timeframe", getattr(PairLocks, "timeframe", ""), raising=False)
    monkeypatch.setattr(PairLocks, "locks", [], raising=False)
    monkeypatch.setattr(Trade, "bt_trades", [], raising=False)
    monkeypatch.setattr(Trade, "bt_trades_open", [], raising=False)


def test_returns_none():
    # Signature states -> None
    assert disable_database_use("5m") is None


@pytest.mark.parametrize("timeframe", ["1m", "5m", "1h", "1d"])
def test_disables_database_for_pairlocks(timeframe):
    disable_database_use(timeframe)
    # enabled (True) -> disabled (False)
    assert PairLocks.use_db is False


@pytest.mark.parametrize("timeframe", ["1m", "5m", "1h", "1d"])
def test_disables_database_for_trade(timeframe):
    disable_database_use(timeframe)
    # enabled (True) -> disabled (False)
    assert Trade.use_db is False


def test_repeated_calls_keep_database_disabled():
    disable_database_use("5m")
    disable_database_use("5m")
    # disabling twice is still disabled, not toggled back
    assert PairLocks.use_db is False
    assert Trade.use_db is False


def test_pairlocks_usable_without_database():
    disable_database_use("5m")
    now = datetime(2020, 1, 1, 12, 0, tzinfo=timezone.utc)
    until = datetime(2020, 1, 1, 13, 0, tzinfo=timezone.utc)
    PairLocks.lock_pair("ETH/BTC", until, now=now)
    # 12:30 lies between lock time 12:00 and lock end 13:00, so the pair is locked
    check = datetime(2020, 1, 1, 12, 30, tzinfo=timezone.utc)
    assert PairLocks.is_pair_locked("ETH/BTC", check)


def test_trades_readable_without_database():
    disable_database_use("5m")
    # in-memory trade lists were emptied and none were added: 0 trades
    assert len(Trade.get_trades_proxy()) == 0


# NOT SETTLED: the documentation never mentions `timeframe`; should it be stored (e.g. on PairLocks to round lock end times), or does it have some other effect?
