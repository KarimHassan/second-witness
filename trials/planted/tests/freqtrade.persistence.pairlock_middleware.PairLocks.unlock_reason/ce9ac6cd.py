import pytest
from datetime import datetime, timedelta, timezone

from freqtrade.persistence.models import init_db
from freqtrade.persistence.pairlock_middleware import PairLocks


# All times are aligned to 5m candles, so rounding of the lock end does not matter.
NOW = datetime(2020, 1, 1, 12, 0, tzinfo=timezone.utc)
UNTIL = NOW + timedelta(hours=2)  # 12:00 + 2h = 14:00


@pytest.fixture(autouse=True, params=[True, False], ids=["database", "in_memory"])
def pairlocks(request, monkeypatch):
    init_db("sqlite://")
    monkeypatch.setattr(PairLocks, "use_db", request.param)
    monkeypatch.setattr(PairLocks, "locks", [])
    monkeypatch.setattr(PairLocks, "timeframe", "5m")


def lock(pair, reason, side="*", until=UNTIL, now=NOW):
    PairLocks.lock_pair(pair, until, reason, now=now, side=side)


def locked(pair, side="*", now=NOW):
    return PairLocks.is_pair_locked(pair, now=now, side=side)


def test_releases_every_pair_with_the_reason():
    lock("ETH/BTC", "target")
    lock("XRP/BTC", "target")
    assert locked("ETH/BTC")
    assert locked("XRP/BTC")

    PairLocks.unlock_reason("target", now=NOW)

    assert not locked("ETH/BTC")
    assert not locked("XRP/BTC")
    # 2 locks created - 2 released = 0 active
    assert len(PairLocks.get_pair_locks(None, now=NOW)) == 0


def test_keeps_locks_with_other_reasons():
    lock("ETH/BTC", "target")
    lock("XRP/BTC", "other")

    PairLocks.unlock_reason("target", now=NOW)

    assert not locked("ETH/BTC")
    assert locked("XRP/BTC")
    # 2 locks - 1 released = 1 active
    assert len(PairLocks.get_pair_locks(None, now=NOW)) == 1


def test_same_pair_with_two_reasons_stays_locked():
    lock("ETH/BTC", "target")
    lock("ETH/BTC", "other")

    PairLocks.unlock_reason("target", now=NOW)

    assert locked("ETH/BTC")
    remaining = PairLocks.get_pair_locks("ETH/BTC", now=NOW)
    # 2 locks - 1 released = 1, the one with reason "other"
    assert [item.reason for item in remaining] == ["other"]


def test_releases_all_duplicate_locks():
    lock("ETH/BTC", "target", until=NOW + timedelta(hours=1))
    lock("ETH/BTC", "target", until=NOW + timedelta(hours=2))
    lock("ETH/BTC", "target", until=NOW + timedelta(hours=3))

    PairLocks.unlock_reason("target", now=NOW)

    assert not locked("ETH/BTC")
    # 3 locks - 3 released = 0
    assert len(PairLocks.get_pair_locks("ETH/BTC", now=NOW)) == 0


@pytest.mark.parametrize("side", ["long", "short", "*"])
def test_releases_locks_on_any_side(side):
    lock("ETH/BTC", "target", side=side)
    assert locked("ETH/BTC", side=side)

    PairLocks.unlock_reason("target", now=NOW)

    assert not locked("ETH/BTC", side=side)


def test_releases_global_lock():
    lock("*", "target")
    assert PairLocks.is_global_lock(now=NOW)

    PairLocks.unlock_reason("target", now=NOW)

    assert not PairLocks.is_global_lock(now=NOW)


def test_unknown_reason_changes_nothing():
    lock("ETH/BTC", "target")

    PairLocks.unlock_reason("missing", now=NOW)

    assert locked("ETH/BTC")


def test_reason_is_not_matched_by_prefix():
    lock("ETH/BTC", "stop")
    lock("XRP/BTC", "stoploss")

    PairLocks.unlock_reason("stop", now=NOW)

    assert not locked("ETH/BTC")
    assert locked("XRP/BTC")


def test_now_defaults_to_current_time():
    current = datetime.now(timezone.utc)
    # current + 1 day is safely in the future
    until = current + timedelta(days=1)
    lock("ETH/BTC", "target", until=until, now=current)
    assert locked("ETH/BTC", now=current)

    PairLocks.unlock_reason("target")

    assert not locked("ETH/BTC", now=current)
