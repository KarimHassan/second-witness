import time

import pytest
from sqlalchemy import create_engine
from sqlalchemy.pool import StaticPool

from backend.db.email_snapshot_store import EmailSnapshotStore


def make_store():
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    return EmailSnapshotStore(engine=engine)


def stash_in_order(store, ids):
    # Oldest first. The pause keeps the stashed_at values distinct.
    for message_id in ids:
        store.stash({"message_id": message_id})
        time.sleep(0.02)


def surviving(store, ids):
    return [i for i in ids if store.get(i) is not None]


@pytest.mark.parametrize(
    "keep, expected_removed, expected_left",
    [
        (0, 5, []),  # 5 - 0 = 5 removed
        (1, 4, ["m4"]),  # 5 - 1 = 4 removed
        (3, 2, ["m2", "m3", "m4"]),  # 5 - 3 = 2 removed
        (5, 0, ["m0", "m1", "m2", "m3", "m4"]),  # 5 - 5 = 0 removed
        (9, 0, ["m0", "m1", "m2", "m3", "m4"]),  # max(5 - 9, 0) = 0 removed
    ],
)
def test_keeps_newest_unreferenced_rows(keep, expected_removed, expected_left):
    store = make_store()
    ids = ["m0", "m1", "m2", "m3", "m4"]
    stash_in_order(store, ids)

    assert store.prune_unreferenced(keep) == expected_removed
    assert surviving(store, ids) == expected_left


def test_order_follows_stash_time_not_message_id():
    store = make_store()
    ids = ["z", "a", "m"]  # z is oldest, m is newest
    stash_in_order(store, ids)

    assert store.prune_unreferenced(2) == 1  # 3 - 2 = 1
    assert surviving(store, ids) == ["a", "m"]


def test_referenced_rows_survive_keep_zero():
    store = make_store()
    ids = ["r0", "u0", "r1", "u1"]
    stash_in_order(store, ids)
    store.promote("r0")
    store.promote("r1")

    assert store.prune_unreferenced(0) == 2  # 4 rows - 2 referenced = 2
    assert surviving(store, ids) == ["r0", "r1"]


def test_old_referenced_rows_are_not_removed_or_counted():
    store = make_store()
    ids = ["r0", "r1", "u0", "u1", "u2"]  # referenced rows are the oldest
    stash_in_order(store, ids)
    store.promote("r0")
    store.promote("r1")

    assert store.prune_unreferenced(1) == 2  # 3 unreferenced - 1 kept = 2
    assert surviving(store, ids) == ["r0", "r1", "u2"]


def test_all_referenced_removes_nothing():
    store = make_store()
    ids = ["r0", "r1", "r2"]
    stash_in_order(store, ids)
    for message_id in ids:
        store.promote(message_id)

    assert store.prune_unreferenced(0) == 0  # 3 rows - 3 referenced = 0
    assert surviving(store, ids) == ids


def test_second_prune_removes_nothing_more():
    store = make_store()
    ids = ["m0", "m1", "m2", "m3"]
    stash_in_order(store, ids)

    assert store.prune_unreferenced(2) == 2  # 4 - 2 = 2
    assert store.prune_unreferenced(2) == 0  # 2 - 2 = 0
    assert surviving(store, ids) == ["m2", "m3"]


def test_restash_does_not_make_a_row_newer():
    store = make_store()
    ids = ["m0", "m1", "m2"]
    stash_in_order(store, ids)
    store.stash({"message_id": "m0"})  # first seen wins, so m0 stays oldest

    assert store.prune_unreferenced(2) == 1  # 3 distinct ids - 2 = 1
    assert surviving(store, ids) == ["m1", "m2"]


def test_empty_store_removes_nothing():
    store = make_store()

    assert store.prune_unreferenced(3) == 0  # no rows, so 0 removed


# NOT SETTLED: whether referenced rows use up places in the most recent `keep`, or `keep` counts only unreferenced rows; which is intended when referenced rows are newer than unreferenced ones?
# NOT SETTLED: the keys `stash` requires and who sets `stashed_at` are not stated; does the store assign it at first stash, as these tests assume, or must the caller supply it (and as what type)?
