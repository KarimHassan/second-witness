import itertools
import sys
from datetime import datetime, timedelta, timezone

import pytest
import sqlalchemy as sa
from sqlalchemy.pool import StaticPool

from backend.db.transaction_audit_store import TransactionAuditStore

_counter = itertools.count(1)


def _audit_table():
    """Find the audit table (the one with a ``seq`` column) among loaded backend metadata."""
    for name, module in list(sys.modules.items()):
        if name != "backend" and not name.startswith("backend."):
            continue
        for obj in list(vars(module).values()):
            metadata = obj if isinstance(obj, sa.MetaData) else getattr(obj, "metadata", None)
            if isinstance(obj, sa.Table):
                metadata = obj.metadata
            if not isinstance(metadata, sa.MetaData):
                continue
            candidates = [t for t in metadata.tables.values() if "seq" in t.c and "audit" in t.name]
            if candidates:
                candidates.sort(key=lambda t: ("txn" not in t.name and "transaction" not in t.name, t.name))
                return candidates[0]
    raise AssertionError("could not locate the audit table")


@pytest.fixture
def env():
    engine = sa.create_engine(
        "sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool
    )
    store = TransactionAuditStore(engine)
    table = _audit_table()
    table.create(engine, checkfirst=True)
    yield store, table, engine
    engine.dispose()


def _event(table, *, minutes=None, surface="ui"):
    n = next(_counter)
    stamp = datetime(2026, 1, 1, tzinfo=timezone.utc) + timedelta(minutes=n if minutes is None else minutes)
    event = {}
    for column in table.c:
        name = column.name
        if name == "seq":
            continue
        try:
            kind = column.type.python_type
        except NotImplementedError:
            kind = str
        if name == "surface":
            value = surface
        elif name in ("action", "event", "event_type", "type", "op", "kind"):
            value = "create"
        elif kind is datetime:
            value = stamp
        elif name in ("ts", "timestamp", "at", "created_at"):
            value = stamp.isoformat()
        elif kind is str:
            value = f"{name}-{n}"
        elif kind in (int, float, bool):
            value = kind(1)
        elif kind is list:
            value = []
        else:
            value = {}
        event[name] = value
    return event


def _seq_of(table, engine, event_id):
    with engine.connect() as conn:
        return conn.execute(sa.select(table.c.seq).where(table.c.id == event_id)).scalar_one()


def test_empty_table_returns_minus_one(env):
    store, _, _ = env
    # documented: -1 on an empty table
    assert store.max_seq() == -1


def test_single_event_returns_its_seq(env):
    store, table, engine = env
    event = _event(table)
    store.append(event)
    result = store.max_seq()
    assert isinstance(result, int)
    # only one event, so it is the newest
    assert result == _seq_of(table, engine, event["id"])


def test_returns_newest_event_seq_after_each_append(env):
    store, table, engine = env
    seen = [store.max_seq()]  # -1
    for _ in range(5):
        event = _event(table)
        store.append(event)
        current = store.max_seq()
        assert current == _seq_of(table, engine, event["id"])
        # seq only grows
        assert current > seen[-1]
        seen.append(current)


def test_append_many_returns_highest_seq(env):
    store, table, engine = env
    events = [_event(table) for _ in range(4)]
    store.append_many(events)
    # highest of the four stored seq values
    assert store.max_seq() == max(_seq_of(table, engine, e["id"]) for e in events)


def test_newest_is_latest_appended_even_with_earlier_timestamp(env):
    store, table, engine = env
    first = _event(table, minutes=1000)
    second = _event(table, minutes=1)
    store.append(first)
    before = store.max_seq()
    store.append(second)
    # a cursor must advance past a later write, whatever its ts
    assert store.max_seq() > before
    assert store.max_seq() == _seq_of(table, engine, second["id"])


def test_repeated_calls_do_not_advance(env):
    store, table, _ = env
    store.append(_event(table))
    first = store.max_seq()
    # no writes between the calls
    assert store.max_seq() == first


def test_dropping_oldest_event_does_not_lower_cursor(env):
    store, table, engine = env
    events = [_event(table) for _ in range(3)]
    for event in events:
        store.append(event)
    before = store.max_seq()
    # simulate the cap dropping the oldest event
    with engine.begin() as conn:
        conn.execute(sa.delete(table).where(table.c.id == events[0]["id"]))
    assert store.max_seq() == before
    newer = _event(table)
    store.append(newer)
    assert store.max_seq() > before
    assert store.max_seq() == _seq_of(table, engine, newer["id"])


def test_value_works_as_since_cursor(env):
    store, table, _ = env
    store.append_many([_event(table) for _ in range(3)])
    cursor = store.max_seq()
    later = [_event(table) for _ in range(2)]
    for event in later:
        store.append(event)
    found = store.since(cursor, upto=store.max_seq(), not_surface="other")
    # only the 2 events written after the cursor, oldest first
    assert [e["id"] for e in found] == [e["id"] for e in later]


# NOT SETTLED: After the newest event is deleted or the table is cleared, should max_seq() return the highest remaining seq (-1 if none) or the highest seq ever issued?
