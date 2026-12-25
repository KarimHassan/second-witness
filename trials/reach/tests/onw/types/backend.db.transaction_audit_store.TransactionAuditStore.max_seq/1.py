import pytest
from sqlalchemy import MetaData, create_engine
from sqlalchemy.pool import StaticPool

from backend.db import transaction_audit_store as store_module
from backend.db.transaction_audit_store import TransactionAuditStore


@pytest.fixture
def store():
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    # Create whatever schema the module exposes, in the private in-memory database.
    for obj in list(vars(store_module).values()):
        metadata = obj if isinstance(obj, MetaData) else getattr(obj, "metadata", None)
        if isinstance(metadata, MetaData):
            metadata.create_all(engine)
    yield TransactionAuditStore(engine=engine)
    engine.dispose()


def make_event(n, txn_id="txn-1", ts=None):
    return {
        "id": f"evt-{n}",
        "ts": ts or f"2026-01-01T00:00:{n:02d}+00:00",
        "txn_id": txn_id,
        "action": "create",
        "surface": "ui",
    }


def ids_between(store, seq, upto):
    events = store.since(seq, upto=upto, not_surface="other-surface")
    return [event["id"] for event in events]


def test_empty_table_returns_minus_one(store):
    assert store.max_seq() == -1  # documented value for an empty table


def test_first_append_moves_past_empty_value(store):
    store.append(make_event(1))
    newest = store.max_seq()
    assert isinstance(newest, int)
    assert newest > -1  # seq only grows from the empty marker
    assert ids_between(store, -1, newest) == ["evt-1"]


def test_each_append_strictly_increases(store):
    seen = [store.max_seq()]  # starts at -1
    for n in range(1, 6):
        store.append(make_event(n, txn_id=f"txn-{n}"))
        seen.append(store.max_seq())
    assert all(later > earlier for earlier, later in zip(seen, seen[1:]))


def test_value_is_the_newest_events_seq(store):
    store.append(make_event(1))
    store.append(make_event(2))
    before_last = store.max_seq()
    store.append(make_event(3))
    newest = store.max_seq()
    # Only the third event lies in (before_last, newest].
    assert ids_between(store, before_last, newest) == ["evt-3"]
    # Nothing lies after the newest seq, however high the upper bound.
    assert ids_between(store, newest, newest + 1000) == []


def test_cursor_captures_exactly_later_batch(store):
    store.append(make_event(1))
    cursor = store.max_seq()
    store.append_many([make_event(2, "txn-2"), make_event(3, "txn-3")])
    newest = store.max_seq()
    assert newest > cursor
    # Events after the cursor: 2 and 3, oldest first.
    assert ids_between(store, cursor, newest) == ["evt-2", "evt-3"]
    assert store.touched_after(cursor, {"txn-1", "txn-2", "txn-3"}) == {"txn-2", "txn-3"}
    assert store.touched_after(newest, {"txn-1", "txn-2", "txn-3"}) == set()


def test_backdated_event_still_advances_cursor(store):
    store.append(make_event(1, ts="2026-06-01T00:00:00+00:00"))
    cursor = store.max_seq()
    store.append(make_event(2, ts="2020-01-01T00:00:00+00:00"))
    newest = store.max_seq()
    assert newest > cursor  # seq only grows, so the later write is after the cursor
    assert ids_between(store, cursor, newest) == ["evt-2"]


def test_reading_does_not_change_value(store):
    store.append(make_event(1))
    first = store.max_seq()
    store.for_txn("txn-1")
    store.has_any_for("txn-1")
    assert store.max_seq() == first
