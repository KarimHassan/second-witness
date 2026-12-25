import pytest
from sqlalchemy import MetaData, Table, create_engine
from sqlalchemy.pool import StaticPool

from backend.db import transaction_audit_store as store_module
from backend.db.transaction_audit_store import TransactionAuditStore


@pytest.fixture
def store():
    engine = create_engine(
        "sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool
    )
    instance = TransactionAuditStore(engine=engine)
    # Create any schema the module exposes; create_all skips existing tables.
    for value in list(vars(store_module).values()):
        if isinstance(value, MetaData):
            value.create_all(engine)
        elif isinstance(value, Table):
            value.create(engine, checkfirst=True)
        elif isinstance(getattr(value, "metadata", None), MetaData):
            value.metadata.create_all(engine)
    yield instance
    engine.dispose()


def make_event(n, *, txn_id="txn-1", surface="ui", ts=None):
    # The event field names are assumed; the outline does not list the schema.
    return {
        "id": f"event-{n}",
        "ts": ts or f"2026-01-01T00:00:{n:02d}+00:00",
        "txn_id": txn_id,
        "action": "update",
        "surface": surface,
    }


def test_empty_table_returns_minus_one(store):
    assert store.max_seq() == -1  # documented value for an empty table


def test_first_event_moves_max_seq_above_empty_value(store):
    store.append(make_event(1))
    result = store.max_seq()
    assert isinstance(result, int)
    assert result > -1  # a stored event is newer than the empty-table marker


def test_each_append_increases_max_seq(store):
    seen = [store.max_seq()]
    for n in range(1, 6):
        store.append(make_event(n))
        seen.append(store.max_seq())
    # 1 empty reading + 5 appends = 6 readings, each larger than the one before
    assert len(seen) == 6
    assert all(later > earlier for earlier, later in zip(seen, seen[1:]))


def test_reading_max_seq_does_not_change_it(store):
    store.append(make_event(1))
    first = store.max_seq()
    assert store.max_seq() == first
    assert store.max_seq() == first


def test_append_many_advances_max_seq(store):
    store.append(make_event(1))
    before = store.max_seq()
    store.append_many([make_event(2), make_event(3), make_event(4)])
    after = store.max_seq()
    assert after > before
    # the cursor taken before the batch selects exactly its 3 events
    rows = store.since(before, upto=after, not_surface="none")
    assert [row["id"] for row in rows] == ["event-2", "event-3", "event-4"]


def test_max_seq_is_a_cursor_with_nothing_after_it(store):
    store.append_many(
        [make_event(1, txn_id="a"), make_event(2, txn_id="b", surface="api")]
    )
    cursor = store.max_seq()
    assert store.touched_after(cursor, {"a", "b"}) == set()


def test_max_seq_is_a_cursor_for_later_events(store):
    store.append(make_event(1, txn_id="a"))
    cursor = store.max_seq()
    store.append(make_event(2, txn_id="b"))
    # only "b" has an event after the cursor
    assert store.touched_after(cursor, {"a", "b"}) == {"b"}


def test_max_seq_covers_every_surface_and_transaction(store):
    store.append(make_event(1, txn_id="a", surface="ui"))
    before = store.max_seq()
    store.append(make_event(2, txn_id="b", surface="api"))
    assert store.max_seq() > before


def test_newest_event_is_followed_by_seq_even_with_older_timestamp(store):
    store.append(make_event(1, ts="2026-06-01T00:00:00+00:00"))
    before = store.max_seq()
    # written later but stamped earlier: a "what happened since" cursor must move
    store.append(make_event(2, ts="2020-01-01T00:00:00+00:00"))
    assert store.max_seq() > before


def test_max_seq_keeps_growing_when_cap_drops_old_events(store, monkeypatch):
    cap_names = [
        name
        for name, value in vars(store_module).items()
        if name.isupper() and "CAP" in name.strip("_").split("_") + [name.strip("_")[-3:]]
        and type(value) is int
    ]
    if not cap_names:
        pytest.skip("no module-level cap constant to lower")
    for name in cap_names:
        monkeypatch.setattr(store_module, name, 3)

    previous = store.max_seq()
    for n in range(1, 11):
        store.append(make_event(n))
        current = store.max_seq()
        assert current > previous
        previous = current

    # 10 appended; if all 10 remain, the cap was never exercised
    if len(store.all()) == 10:
        pytest.skip("lowering the constant did not trigger the cap")
