import datetime as dt
import itertools

import pytest
from sqlalchemy import MetaData, Table, create_engine, inspect
from sqlalchemy.pool import StaticPool

from backend.db import transaction_audit_store as store_module
from backend.db.transaction_audit_store import TransactionAuditStore

_counter = itertools.count(1)


def _declared_tables():
    found = []
    for obj in list(vars(store_module).values()):
        if isinstance(obj, Table):
            found.append(obj)
        elif isinstance(obj, MetaData):
            found.extend(obj.tables.values())
        elif isinstance(getattr(obj, "__table__", None), Table):
            found.append(obj.__table__)
    return found


def _make():
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    store = TransactionAuditStore(engine)
    if not inspect(engine).get_table_names():
        for table in _declared_tables():
            table.metadata.create_all(engine)
    return store, engine


def _audit_table(engine):
    candidates = _declared_tables()
    if not candidates:
        reflected = MetaData()
        reflected.reflect(engine)
        candidates = list(reflected.tables.values())
    for table in candidates:
        if "seq" in table.c and "txn_id" in table.c:
            return table
    pytest.fail("could not locate the audit table")


def _event(engine, txn_id, ts="2024-01-01T00:00:00+00:00"):
    n = next(_counter)
    event = {}
    for column in _audit_table(engine).columns:
        if column.name == "seq":
            continue
        try:
            kind = column.type.python_type
        except NotImplementedError:
            kind = str
        if kind is int:
            value = 0
        elif kind is float:
            value = 0.0
        elif kind is bool:
            value = False
        elif kind is dict:
            value = {}
        elif kind is list:
            value = []
        elif kind is dt.datetime:
            value = dt.datetime.fromisoformat(ts)
        else:
            value = "x"
        event[column.name] = value
    event.update({"id": f"event-{n}", "txn_id": txn_id})
    if "ts" in event and isinstance(event["ts"], str):
        event["ts"] = ts
    if "surface" in event:
        event["surface"] = "ui"
    if "action" in event:
        event["action"] = "update"
    return event


def test_empty_table_returns_minus_one():
    store, _ = _make()
    assert store.max_seq() == -1  # documented value for an empty table


def test_returns_int_above_empty_sentinel_after_append():
    store, engine = _make()
    store.append(_event(engine, "t1"))
    result = store.max_seq()
    assert isinstance(result, int)
    assert result > -1  # one event exists, so not the empty value


def test_strictly_increases_with_each_append():
    store, engine = _make()
    seen = [store.max_seq()]  # starts at -1
    for i in range(5):
        store.append(_event(engine, f"t{i}"))
        seen.append(store.max_seq())
    assert all(later > earlier for earlier, later in zip(seen, seen[1:]))


def test_repeated_reads_are_stable():
    store, engine = _make()
    store.append(_event(engine, "t1"))
    first = store.max_seq()
    assert store.max_seq() == first  # no new events, so same newest seq


def test_cursor_covers_all_events():
    store, engine = _make()
    store.append_many([_event(engine, f"t{i}") for i in range(4)])
    rows = store.since(-1, upto=store.max_seq(), not_surface="other")
    assert len(rows) == 4  # all 4 appended events lie in (-1, max_seq]


def test_cursor_isolates_later_events():
    store, engine = _make()
    store.append_many([_event(engine, "old-1"), _event(engine, "old-2")])
    cursor = store.max_seq()
    ids = {"old-1", "old-2", "new"}
    assert store.touched_after(cursor, ids) == set()  # nothing after newest
    store.append(_event(engine, "new"))
    assert store.touched_after(cursor, ids) == {"new"}  # only the later one
    rows = store.since(cursor, upto=store.max_seq(), not_surface="other")
    assert len(rows) == 1  # 3 total - 2 before the cursor = 1


def test_backdated_event_still_advances_cursor():
    store, engine = _make()
    store.append(_event(engine, "t1", ts="2024-06-01T00:00:00+00:00"))
    cursor = store.max_seq()
    store.append(_event(engine, "t2", ts="2020-01-01T00:00:00+00:00"))
    assert store.max_seq() > cursor  # seq only grows, whatever the ts
    assert store.touched_after(cursor, {"t1", "t2"}) == {"t2"}
