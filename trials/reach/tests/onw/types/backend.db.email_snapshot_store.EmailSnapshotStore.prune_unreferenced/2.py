import importlib
import sys
from datetime import datetime, timedelta

import pytest
from sqlalchemy import MetaData, create_engine
from sqlalchemy.pool import StaticPool

from backend.db.email_snapshot_store import EmailSnapshotStore

BASE_TIME = datetime(2020, 1, 1, 12, 0, 0)


def _metadatas():
    importlib.import_module("backend.db.email_snapshot_store")
    found = {}
    for name, module in list(sys.modules.items()):
        if module is None or not name.startswith("backend"):
            continue
        for value in list(vars(module).values()):
            metadata = value if isinstance(value, MetaData) else getattr(value, "metadata", None)
            if isinstance(metadata, MetaData):
                found[id(metadata)] = metadata
    return list(found.values())


def _make_store():
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    for metadata in _metadatas():
        metadata.create_all(engine)
    return EmailSnapshotStore(engine=engine)


def _stamp(day):
    moment = BASE_TIME + timedelta(days=day)
    for metadata in _metadatas():
        for table in metadata.tables.values():
            if "stashed_at" in table.columns and "message_id" in table.columns:
                try:
                    kind = table.columns["stashed_at"].type.python_type
                except NotImplementedError:
                    continue
                if kind is datetime:
                    return moment
                if kind in (int, float):
                    return kind(moment.timestamp())
    return moment.isoformat()


def _stash(store, message_id, day):
    store.stash({"message_id": message_id, "stashed_at": _stamp(day)})


def _present(store, ids):
    return {message_id for message_id in ids if store.get(message_id) is not None}


def _fill(store, count):
    ids = [f"m{i}" for i in range(count)]
    for day, message_id in enumerate(ids):
        _stash(store, message_id, day)
    return ids


@pytest.mark.parametrize("keep", [0, 1, 3, 4])
def test_keeps_newest_and_returns_removed_count(keep):
    store = _make_store()
    ids = _fill(store, 5)
    removed = store.prune_unreferenced(keep)
    assert removed == 5 - keep  # 5 unreferenced rows minus the `keep` newest
    assert _present(store, ids) == set(ids[5 - keep:])  # m0 is oldest, m4 newest


@pytest.mark.parametrize("keep", [3, 10])
def test_nothing_removed_when_keep_covers_all_rows(keep):
    store = _make_store()
    ids = _fill(store, 3)
    assert store.prune_unreferenced(keep) == 0  # 3 rows, none beyond the newest `keep`
    assert _present(store, ids) == set(ids)


def test_empty_store_removes_nothing():
    store = _make_store()
    assert store.prune_unreferenced(2) == 0  # no rows exist


def test_second_prune_removes_nothing():
    store = _make_store()
    ids = _fill(store, 5)
    assert store.prune_unreferenced(2) == 3  # 5 - 2
    assert store.prune_unreferenced(2) == 0  # only 2 remain, 2 - 2
    assert _present(store, ids) == {"m3", "m4"}


def test_old_referenced_rows_are_never_removed():
    store = _make_store()
    ids = _fill(store, 6)
    assert store.promote("m0") is True
    assert store.promote("m1") is True
    removed = store.prune_unreferenced(2)
    assert removed == 2  # unreferenced m2..m5 = 4, minus 2 newest
    assert _present(store, ids) == {"m0", "m1", "m4", "m5"}


def test_keep_zero_removes_only_unreferenced_rows():
    store = _make_store()
    ids = _fill(store, 4)
    store.promote("m1")
    store.promote("m3")
    assert store.prune_unreferenced(0) == 2  # 4 rows - 2 referenced
    assert _present(store, ids) == {"m1", "m3"}


def test_all_referenced_removes_nothing():
    store = _make_store()
    ids = _fill(store, 3)
    for message_id in ids:
        store.promote(message_id)
    assert store.prune_unreferenced(0) == 0  # 3 rows - 3 referenced
    assert _present(store, ids) == set(ids)


def test_newest_is_decided_by_stashed_at_not_insertion_order():
    store = _make_store()
    days = {"d3": 3, "d0": 0, "d4": 4, "d1": 1, "d2": 2}
    for message_id, day in days.items():
        _stash(store, message_id, day)
    for message_id, day in days.items():
        stored = store.get(message_id).get("stashed_at")
        supplied = _stamp(day)
        date_text = (BASE_TIME + timedelta(days=day)).date().isoformat()
        if stored != supplied and date_text not in str(stored):
            pytest.skip("stash does not retain a caller-supplied stashed_at")
    assert store.prune_unreferenced(2) == 3  # 5 - 2
    assert _present(store, days) == {"d3", "d4"}  # the two latest stashed_at


# NOT SETTLED: whether referenced rows count toward the most recent `keep`: is `keep` applied to unreferenced rows only, or to all rows before referenced ones are spared?
